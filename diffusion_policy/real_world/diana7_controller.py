import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import enum
import threading
import multiprocessing as mp
from multiprocessing.managers import SharedMemoryManager
import scipy.interpolate as si
import scipy.spatial.transform as st
import numpy as np
from diffusion_policy.DianaApi import DianaApi
from diffusion_policy.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer
from diffusion_policy.common.pose_trajectory_interpolator import PoseTrajectoryInterpolator

class Command(enum.Enum):
    STOP = 0
    SERVOL = 1
    SCHEDULE_WAYPOINT = 2


class Diana7Controller(mp.Process):
    """
    To ensure sending command to the robot with predictable latency
    this controller need its separate process (due to python GIL)
    """


    def __init__(self,
            shm_manager: SharedMemoryManager, 
            robot_ip, # 机械臂ip
            joint_num,
            frequency=50, # 机械臂频率
            lookahead_time=0.1, # 路径的预测时间，用于平滑轨迹
            gain=300,
            max_pos_speed=0.25, # 5% of max speed
            max_rot_speed=0.16, # 5% of max speed
            launch_timeout=3,
            tcp_offset_pose=None, # 末端执行器的偏移位置
            payload_info=None, # 负载信息，第一位为质量，2-4为质心，5-10为张量，大小为10的数组
            joints_init=None, # 初始关节角度
            joints_init_speed=1.05, # 初始关节速度
            pose_init=False, # 是否初始化位置
            soft_real_time=False, #软实时调度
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
        if payload_info is not None:
            payload_mass = payload_info[0]
            payload_cog = payload_info[1:3]
            if payload_mass is not None:
                assert 0 <= payload_mass <= 5
            if payload_cog is not None:
                payload_cog = np.array(payload_cog)
                assert payload_cog.shape == (3,)
                assert payload_mass is not None
        if joints_init is not None:
            joints_init = np.array(joints_init)
            assert joints_init.shape == (6,)

        super().__init__(name="Diana7PositionalController")
        self.robot_ip = robot_ip
        self.joint_num = joint_num
        self.frequency = frequency
        self.lookahead_time = lookahead_time
        self.gain = gain
        self.max_pos_speed = max_pos_speed
        self.max_rot_speed = max_rot_speed
        self.launch_timeout = launch_timeout
        self.tcp_offset_pose = tcp_offset_pose
        self.payload_info = payload_info
        self.joints_init = joints_init
        self.joints_init_speed = joints_init_speed
        self.pose_init = pose_init
        self.soft_real_time = soft_real_time
        self.verbose = verbose



        # build input queue
        example = {
            'cmd': Command.SERVOL.value,
            'target_pose': np.array([0.5, 0.0, 0.4, 0.0, 0.0, 0.0], dtype=np.float64),
            'duration': 0.0,
            'target_time': 0.0
        }
        input_queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            buffer_size=256*256
        )
        

        # build ring buffer
        if receive_keys is None:
            receive_keys = [
                'TcpPos', # 末端位置
                'JointPos', # 关节角度
                'JointAngularVel', # 关节角速度
                'TcpPosVel', # 末端速度（线速度+角速度）

                'TargetTCPPose',
            ]
        example = dict()
        for key in receive_keys:
            if key == 'TcpPos':
                tcpPos = [0.0] * 6
                example[key] = np.array(tcpPos)
            elif key == "JointPos":
                jointPos = [0.0] * joint_num
                example[key] = np.array(jointPos)
            elif key == "JointAngularVel":
                jointAngularVel = [0.0] * joint_num
                example[key] = np.array(jointAngularVel)
            elif key == "TcpPosVel":
                tcpPosVel = [0.0] * 6
                example[key] = np.array(tcpPosVel)
            elif key == "TargetTCPPose":
                target_pose = [0.0] * 6
                example[key] = np.array(target_pose)
        example['robot_receive_timestamp'] = time.time()
        ring_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            get_max_k=get_max_k,
            get_time_budget=0.4,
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
            print(f"[Diana7PositionalController] Controller process spawned at {self.pid}")
        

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
        assert pose.shape == (6,)

        message = {
            'cmd': Command.SERVOL.value,
            'target_pose': pose,
            'duration': duration
        }
        self.input_queue.put(message)
    
    def schedule_waypoint(self, pose, target_time):
        assert target_time > time.time()
        pose = np.array(pose)
        assert pose.shape == (6,)

        message = {
            'cmd': Command.SCHEDULE_WAYPOINT.value,
            'target_pose': pose,
            'target_time': target_time
        }
        self.input_queue.put(message)
    
    # ========= hepler methods ============
    def calculate_velocity(self, jacob_matrix, joint_angular_vel):
        assert jacob_matrix.shape == (6, self.joint_num)
        assert joint_angular_vel.shape == (self.joint_num,)

        # calculate velocity
        velocity = np.dot(jacob_matrix, joint_angular_vel)
        return velocity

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
        netInfo=(robot_ip, 0, 0, 0, 0, 0)
        DianaApi.initSrv(netInfo)

        try:
            if self.verbose:
                print(f"[Diana7PositionalController] Connect to robot: {robot_ip}")

            # set parameters
            # if self.tcp_offset_pose is not None:
            #     DianaApi.setDefaultActiveTcpPose(self.tcp_offset_pose, robot_ip)
            if self.payload_info is not None:
                assert DianaApi.setActiveTcpPayload(self.payload_info, robot_ip)

            # init pose in tcp    
            init_pose = [0.344, -0.286, 0.032, 0, 0, 0] # 0.032
            if not self.pose_init:
                DianaApi.getTcpPos(init_pose, robot_ip)
                init_duration = 0.1
            else:
                init_duration = 5
            init = {
            'cmd': Command.SERVOL.value,
            'target_pose': np.array(init_pose, dtype=np.float64),
            'duration': init_duration,
            }
            self.input_queue.put(init)

            # init pose in joint
            if self.joints_init is not None:
                print("try to moveJpose")
                assert DianaApi.moveJToPose(pose=self.joints_init, v=self.joints_init_speed, a=0.04, ipAddress=robot_ip)
                time.sleep(5)

            # main loop
            dt = 1. / self.frequency
            curr_pose = [0.0] * 6
            DianaApi.getTcpPos(curr_pose, robot_ip)
            print("curr_pose:", curr_pose)
            # use monotonic time to make sure the control loop never go backward
            curr_t = time.monotonic()
            last_waypoint_time = curr_t
            pose_interp = PoseTrajectoryInterpolator(
                times=[curr_t],
                poses=[curr_pose]
            )
            
            iter_idx = 0
            keep_running = True
            target_pose = None
            while keep_running:
                # start control iteration
                t_start = time.monotonic()

                # send command to robot
                t_now = time.monotonic()
                # diff = t_now - pose_interp.times[-1]
                # if diff > 0:
                #     print('extrapolate', diff)
                pose_command = pose_interp(t_now)
                # print("next pose: ", pose_command)
                assert DianaApi.servoL(tcp_pose=pose_command, 
                    t=dt, 
                    ah_t=self.lookahead_time,
                    gain=self.gain,
                    scale=1,
                    ipAddress=robot_ip)
                
                if DianaApi.getRobotState(robot_ip) == 6:
                    DianaApi.cleanErrorInfo(robot_ip)
                    target_pose = None

                # update robot state
                state = dict()
                for key in self.receive_keys:
                    if key == 'TcpPos':
                        tcpPos = [0.0] * 6
                        DianaApi.getTcpPos(tcpPos, robot_ip)
                        state[key] = np.array(tcpPos)
                    elif key == "JointPos":
                        jointPos = [0.0] * self.joint_num
                        DianaApi.getJointPos(jointPos, robot_ip)
                        state[key] = np.array(jointPos)
                    elif key == "JointAngularVel":
                        jointAngularVel = [0.0] * self.joint_num
                        DianaApi.getJointAngularVel(jointAngularVel, robot_ip)
                        state[key] = np.array(jointAngularVel)
                    elif key == 'TcpPosVel':
                        matrix_jacobi =[0] * 6 * self.joint_num
                        DianaApi. getJacobiMatrix (matrix_jacobi,robot_ip)
                        state[key] = np.array(self.calculate_velocity(np.array(matrix_jacobi).reshape(6, self.joint_num), np.array(jointAngularVel)))
                    elif key == 'TargetTCPPose':
                        if target_pose is not None:
                            state[key] = np.array(target_pose)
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
                            print("[Diana7PositionalController] New pose target:{} duration:{}s".format(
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
                    else:
                        keep_running = False
                        break

                # regulate frequency
                elapsed_time = time.monotonic() - t_start
                sleep_time = dt - elapsed_time
                if sleep_time > 0:
                    timer = threading.Timer(sleep_time, lambda: None)
                    timer.start()
                    timer.join()

                # first loop successful, ready to receive command
                if iter_idx == 0:
                    self.ready_event.set()
                iter_idx += 1

                if self.verbose:
                    print(f"[Diana7PositionalController] Actual frequency {1/(time.perf_counter() - t_start)}")

        finally:
            # manditory cleanup
            # decelerate
            if DianaApi.getRobotState(robot_ip) == 0:
                DianaApi.stop(robot_ip)

            # terminate
            # rtde_c.stopScript()
            DianaApi.destroySrv(robot_ip)
            self.ready_event.set()

            if self.verbose:
                print(f"[Diana7PositionalController] Disconnected from robot: {robot_ip}")
