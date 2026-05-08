import os
import time
import enum
import threading
import multiprocessing as mp
from multiprocessing.managers import SharedMemoryManager
import scipy.interpolate as si
import scipy.spatial.transform as st
import numpy as np
from scipy.spatial.transform import Rotation as R
from cprint import cprint
from franky import *
import traceback

from diffusion_policy.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer
from diffusion_policy.common.pose_trajectory_interpolator import PoseTrajectoryInterpolator

class Command(enum.Enum):
    STOP = 0
    SERVOL = 1
    SCHEDULE_WAYPOINT = 2
    JOINT_RESET = 3

def quaternion_to_rotation_vector(quaternion):
    # Create a Rotation object from the quaternion
    rotation = R.from_quat(quaternion)
    
    # Convert to a rotation vector
    rotation_vector = rotation.as_rotvec()
    
    return rotation_vector

def rotvec2quat(rot_vec):
    rotation = R.from_rotvec(rot_vec)
    quat = rotation.as_quat()
    return quat

class FrankyController(mp.Process):
    """
    To ensure sending command to the robot with predictable latency
    this controller need its separate process (due to python GIL)
    """


    def __init__(self,
            shm_manager: SharedMemoryManager, 
            robot_ip, 
            frequency=125, 
            lookahead_time=0.1, 
            gain=300,
            max_pos_speed=0.25, # 5% of max speed
            max_rot_speed=0.16, # 5% of max speed
            launch_timeout=3,
            tcp_offset_pose=None, # (0,0,0.1943)
            payload_mass=None,
            payload_cog=None,
            joints_init=None,
            joints_init_speed=1.05,
            gripper_active=False,
            soft_real_time=False,
            verbose=False,
            receive_keys=None,
            get_max_k=128,
            ):
        """
        frequency: CB2=125, UR3e=500
        lookahead_time: [0.03, 0.2]s smoothens the trajectory with this lookahead time
        gain: [100, 2000] proportional gain for following target position
        max_pos_speed: m/s
        max_rot_speed: rad/s
        tcp_offset_pose: 6d pose
        payload_mass: float
        payload_cog: 3d position, center of gravity
        soft_real_time: enables round-robin scheduling and real-time priority
            requires running scripts/rtprio_setup.sh before hand.

        """
        # verify
        assert 0 < frequency <= 500
        assert 0.03 <= lookahead_time <= 0.2
        assert 100 <= gain <= 2000
        assert 0 < max_pos_speed
        assert 0 < max_rot_speed
        if tcp_offset_pose is not None:
            tcp_offset_pose = np.array(tcp_offset_pose)
            assert tcp_offset_pose.shape == (6,)
        if payload_mass is not None:
            assert 0 <= payload_mass <= 5
        if payload_cog is not None:
            payload_cog = np.array(payload_cog)
            assert payload_cog.shape == (3,)
            assert payload_mass is not None
        # if joints_init is not None:
        #     joints_init = np.array(joints_init)
        #     assert joints_init.shape == (7,)

        super().__init__(name="FrankyController")
        self.robot_ip = robot_ip
        self.frequency = frequency
        self.lookahead_time = lookahead_time
        self.gain = gain
        self.max_pos_speed = max_pos_speed
        self.max_rot_speed = max_rot_speed
        self.launch_timeout = launch_timeout
        self.tcp_offset_pose = tcp_offset_pose
        self.payload_mass = payload_mass
        self.payload_cog = payload_cog
        self.joints_init = joints_init
        self.joints_init_speed = joints_init_speed
        self.soft_real_time = soft_real_time
        self.verbose = verbose

        # build input queue
        example = {
            'cmd': Command.SERVOL.value,
            'target_pose': np.zeros((6,), dtype=np.float64),
            'duration': 0.0,
            'target_time': 0.0
        }
        input_queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            buffer_size=256
        )

        # build ring buffer
        if receive_keys is None:
            receive_keys = [
                'ActualTCPPose',
                'ActualTCPSpeed',
                'ActualQ',
                'ActualQd',

                'TargetTCPPose',
                # 'TargetTCPSpeed',
                # 'TargetQ',
                # 'TargetQd'
            ]
            # receive_keys = [
            #     'current_cartesian_state.pose.end_effector_pose',
            #     'current_cartesian_state.velocity.end_effector_twist',
            #     'current_joint_state.position',
            #     'current_joint_state.velocity',
            # ]
        robot = Robot(self.robot_ip)
        cartesian_state = robot.current_cartesian_state
        joint_state = robot.current_joint_state
        example = dict()
        for key in receive_keys:
            # example[key] = np.array(getattr(rtde_r, 'get'+key)())
            if key == 'ActualTCPPose':
                example[key] = self.get_eef_pose(cartesian_state)
            elif key == 'ActualTCPSpeed':
                ee_twist = cartesian_state.velocity.end_effector_twist
                lin = ee_twist.linear
                ang = ee_twist.angular
                example[key] = np.hstack((lin,ang))
            elif key == 'ActualQ':
                example[key] = joint_state.position
            elif key == 'ActualQd':
                example[key] = joint_state.velocity
            elif key == "TargetTCPPose":
                example[key] = np.zeros(self.get_eef_pose(cartesian_state).shape)




        example['robot_receive_timestamp'] = time.time()
        ring_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            get_max_k=get_max_k,
            get_time_budget=0.2,
            put_desired_frequency=frequency
        )

        self.ready_event = mp.Event()
        self.input_queue = input_queue
        self.ring_buffer = ring_buffer
        self.receive_keys = receive_keys
    
    # ========= launch method ===========
    def start(self, wait=True):
        super().start()
        if wait:
            self.start_wait()
        if self.verbose:
            print(f"[FrankyController] Controller process spawned at {self.pid}")

    def stop(self, wait=True):
        message = {
            'cmd': Command.STOP.value
        }
        self.input_queue.put(message)
        if wait:
            self.stop_wait()

    def start_wait(self):
        self.ready_event.wait(self.launch_timeout)
        assert self.is_alive()
    
    def stop_wait(self):
        self.join()
    
    @property
    def is_ready(self):
        return self.ready_event.is_set()

    # ========= context manager ===========
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        
    # ========= command methods ============
    def servoL(self, pose, duration=0.1):
        """
        duration: desired time to reach pose
        """
        assert self.is_alive()
        assert(duration >= (1/self.frequency))
        pose = np.array(pose)
        assert pose.shape[0] >= 6

        message = {
            'cmd': Command.SERVOL.value,
            'target_pose': pose,
            'duration': duration
        }
        self.input_queue.put(message)
    
    def schedule_waypoint(self, pose, target_time):
        assert target_time > time.time()
        pose = np.array(pose)
        if pose.shape[0] < 6:
            print(pose)
        assert pose.shape[0] >= 6 #TODO

        message = {
            'cmd': Command.SCHEDULE_WAYPOINT.value,
            'target_pose': pose,
            'target_time': target_time
        }
        self.input_queue.put(message)

    def get_eef_pose(self, franky_cartesian_state):
        cartesian_state = franky_cartesian_state
        ee_affine = cartesian_state.pose.end_effector_pose
        t = ee_affine.translation
        q = ee_affine.quaternion
        return(np.hstack((t,quaternion_to_rotation_vector(q))))
    
    def joint_reset(self, robot):
        robot.relative_dynamics_factor = 0.05
        motion = CartesianMotion(Affine(self.joints_init['translate'], self.joints_init['quaternion']), ReferenceType.Absolute)
        robot.move(motion)

    # ========= receive APIs =============
    def get_state(self, k=None, out=None):
        if k is None:
            return self.ring_buffer.get(out=out)
        else:
            return self.ring_buffer.get_last_k(k=k,out=out)
    
    def get_all_state(self):
        return self.ring_buffer.get_all()
    
    # ========= main loop in process ============
    def run(self):
        # enable soft real-time
        if self.soft_real_time:
            os.sched_setscheduler(
                0, os.SCHED_RR, os.sched_param(20))

        # start rtde
        robot_ip = self.robot_ip
        robot = Robot(robot_ip)
        robot.recover_from_errors()
        cartesian_state = robot.current_cartesian_state
        joint_state = robot.current_joint_state

        try:
            if self.verbose:
                print(f"[FrankyController] Connect to robot: {robot_ip}")

            # set parameters
            if self.tcp_offset_pose is not None: #TODO
                pass
            if self.payload_mass is not None: #TODO
                if self.payload_cog is not None:
                    pass
                else:
                    pass
            
            # init pose
            if self.joints_init is not None:
                try:
                    self.joint_reset(robot)
                    cprint.info("[FrankyController] Joint reset finished")
                except Exception as e:
                    print(f"An error occurred: {e}")
                    traceback.print_exc()
                


            # main loop
            dt = 1. / self.frequency
            curr_pose = self.get_eef_pose(cartesian_state)
            # use monotonic time to make sure the control loop never go backward
            curr_t = time.monotonic()
            last_waypoint_time = curr_t
            pose_interp = PoseTrajectoryInterpolator(
                times=[curr_t],
                poses=[curr_pose]
            )
            
            iter_idx = 0
            keep_running = True
            while keep_running:
                # start control iteration
                t_start = time.monotonic()

                # send command to robot
                t_now = time.monotonic()
                # diff = t_now - pose_interp.times[-1]
                # if diff > 0:
                #     print('extrapolate', diff)
                pose_command = pose_interp(t_now)
                cprint.info(pose_command)
                t = pose_command[:3]
                q = rotvec2quat(pose_command[3:])
                try:
                    robot.relative_dynamics_factor = 0.05
                    motion = CartesianMotion(Affine(t, q), ReferenceType.Absolute)
                    robot.move(motion)
                except Exception as e:
                    cprint.err("Move error accurs!")
                # vel = 0.5
                # acc = 0.5
                # assert rtde_c.servoL(pose_command, 
                #     vel, acc, # dummy, not used by ur5
                #     dt, 
                #     self.lookahead_time, 
                #     self.gain)
                
                # update robot state
                state = dict()
                for key in self.receive_keys:
                    if key == 'ActualTCPPose':
                        state[key] = self.get_eef_pose(cartesian_state)
                    elif key == 'ActualTCPSpeed':
                        ee_twist = cartesian_state.velocity.end_effector_twist
                        lin = ee_twist.linear
                        ang = ee_twist.angular
                        state[key] = np.hstack((lin,ang))
                    elif key == 'ActualQ':
                        state[key] = joint_state.position
                    elif key == 'ActualQd':
                        state[key] = joint_state.velocity
                    elif key == "TargetTCPPose":
                        state[key] = np.zeros(self.get_eef_pose(cartesian_state).shape)
                state['robot_receive_timestamp'] = time.time()
                self.ring_buffer.put(state)

                # fetch command from queue
                try:
                    commands = self.input_queue.get_all()
                    n_cmd = len(commands['cmd'])
                except Empty:
                    n_cmd = 0

                # execute commands
                for i in range(n_cmd):
                    command = dict()
                    for key, value in commands.items():
                        command[key] = value[i]
                    cmd = command['cmd']

                    if cmd == Command.STOP.value:
                        keep_running = False
                        # stop immediately, ignore later commands
                        break
                    elif cmd == Command.SERVOL.value:
                        # since curr_pose always lag behind curr_target_pose
                        # if we start the next interpolation with curr_pose
                        # the command robot receive will have discontinouity 
                        # and cause jittery robot behavior.
                        target_pose = command['target_pose']
                        duration = float(command['duration'])
                        curr_time = t_now + dt
                        t_insert = curr_time + duration
                        pose_interp = pose_interp.drive_to_waypoint(
                            pose=target_pose,
                            time=t_insert,
                            curr_time=curr_time,
                            max_pos_speed=self.max_pos_speed,
                            max_rot_speed=self.max_rot_speed
                        )
                        last_waypoint_time = t_insert
                        if self.verbose:
                            print("[FrankyController] New pose target:{} duration:{}s".format(
                                target_pose, duration))
                    elif cmd == Command.SCHEDULE_WAYPOINT.value:
                        target_pose = command['target_pose']
                        target_time = float(command['target_time'])
                        # translate global time to monotonic time
                        target_time = time.monotonic() - time.time() + target_time
                        curr_time = t_now + dt
                        pose_interp = pose_interp.schedule_waypoint(
                            pose=target_pose,
                            time=target_time,
                            max_pos_speed=self.max_pos_speed,
                            max_rot_speed=self.max_rot_speed,
                            curr_time=curr_time,
                            last_waypoint_time=last_waypoint_time
                        )
                        last_waypoint_time = target_time
                    elif cmd == Command.JOINT_RESET.value:  # TODO: ADD GO HOME FUNCTION
                        print("[FrankyController] Joint reset...")
                        try:
                            self.joint_reset(robot)
                            print("[FrankyController] Joint reset finished")
                        except Exception as e:
                            print(f"An error occurred: {e}")
                            traceback.print_exc()
                    else:
                        keep_running = False
                        break

                # regulate frequency
                elapsed_time = time.monotonic() - t_start
                sleep_time = dt - elapsed_time
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    # timer = threading.Timer(sleep_time, lambda: None)
                    # timer.start()
                    # timer.join()

                # first loop successful, ready to receive command
                if iter_idx == 0:
                    self.ready_event.set()
                iter_idx += 1

                if self.verbose:
                    print(f"[FrankyPositionalController] Actual frequency {1/(time.perf_counter() - t_start)}")

        finally:
            # manditory cleanup
            robot.move(CartesianStopMotion())
            robot.move(CartesianVelocityStopMotion())
            self.ready_event.set()

            if self.verbose:
                print(f"[FrankyController] Disconnected from robot: {robot_ip}")
