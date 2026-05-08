import sys
import os
from typing import Union
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import enum
import threading
import torch
import multiprocessing as mp
from multiprocessing.managers import SharedMemoryManager
import scipy.interpolate as si
import scipy.spatial.transform as st
from scipy.spatial.transform import Rotation as R
import numpy as np
import cv2
from franka_gripper.msg import GraspActionGoal, GraspAction, GraspGoal
from franka_gripper.msg import MoveAction, MoveGoal
from polymetis import RobotInterface
from diffusion_policy.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer
from diffusion_policy.common.pose_trajectory_interpolator import PoseTrajectoryInterpolator

class Command(enum.Enum):
    STOP = 0
    SERVOL = 1
    SCHEDULE_WAYPOINT = 2
    JOINT_RESET = 3


class FrankaController(mp.Process):
    """
    To ensure sending command to the robot with predictable latency
    this controller need its separate process (due to python GIL)
    """


    def __init__(self,
            shm_manager: SharedMemoryManager, 
            robot_ip, # 机械臂ip
            joint_num,
            frequency=100, # 机械臂频率
            lookahead_time=0.1, # 路径的预测时间，用于平滑轨迹
            gain=300,
            max_pos_speed=0.25, # 5% of max speed
            max_rot_speed=0.16, # 5% of max speed
            launch_timeout=3,
            tcp_offset_pose=None, # 末端执行器的偏移位置
            payload_info=None, # 负载信息，第一位为质量，2-4为质心，5-10为张量，大小为10的数组
            init_joints=False, # 是否初始化关节
            joints_init=[0.09162008114028396,
                -0.19826458111314524,
                -0.01990020486871322,
                -2.4732269941140346,
                -0.01307073642274261,
                2.30396583422025,
                0.8480939705504309], # 初始关节角度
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
            joints_init = torch.tensor(joints_init)
            assert joints_init.shape == (7,)

        super().__init__(name="FrankaPositionalController")
        self.robot_ip = "localhost"
        # self.robot_ip = robot_ip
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
        self.init_joints = init_joints
        self.joints_init_speed = joints_init_speed
        self.pose_init = pose_init
        self.soft_real_time = soft_real_time
        self.verbose = verbose
        self.paused = False


        # build input queue
        example = {
            'cmd': Command.SERVOL.value,
            'target': np.array([0.5, 0.0, 0.4, 0.0, 0.0, 0.0], dtype=np.float64),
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
                # 'TcpPosVel', # 末端速度（线速度+角速度）

                'TargetTCPPose',
                'Paused',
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
                tcpPosVel = [0.0] * 7
                example[key] = np.array(tcpPosVel)
            elif key == "TargetTCPPose":
                target_pose = [0.0] * 6
                example[key] = np.array(target_pose)
            elif key == "Paused":
                paused = False
                example[key] = np.array(paused)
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
            print(f"[FrankaPositionalController] Controller process spawned at {self.pid}")
        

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
            'target': pose,
            'duration': duration
        }
        self.input_queue.put(message)
    
    def schedule_waypoint(self, pose, target_time):
        # print("pose: ", pose)
        assert target_time > time.time()
        pose = np.array(pose)
        assert pose.shape == (6,)

        message = {
            'cmd': Command.SCHEDULE_WAYPOINT.value,
            'target': pose,
            'target_time': target_time
        }
        self.input_queue.put(message)

    def joint_reset(self):
        self.paused = True
        message = {
            'cmd': Command.JOINT_RESET.value,
            'duration':0.0,
        }
        self.input_queue.put(message)
    
    # ========= hepler methods ============
    def calculate_velocity(self, jacob_matrix, joint_angular_vel):
        assert jacob_matrix.shape == (6, self.joint_num)
        assert joint_angular_vel.shape == (self.joint_num,)

        # calculate velocity
        velocity = np.dot(jacob_matrix, joint_angular_vel)
        return velocity

    def quat2rotvec(self, quat):
        rotation = R.from_quat(quat)
        rot_vec = rotation.as_rotvec()
        return torch.tensor(rot_vec)
    
    def rotvec2quat(self, rot_vec):
        rotation = R.from_rotvec(rot_vec)
        quat = rotation.as_quat()
        return torch.tensor(quat)
    
    def getTcpPos(self, ee_pos, ee_quat):
        rotation = R.from_quat(ee_quat)
        rot_vec = rotation.as_rotvec()
        rot_vec = torch.tensor(rot_vec)
        TcpPos = torch.cat((ee_pos, rot_vec), dim=0)
        return TcpPos
    
    def splitTcpPos(self, TcpPos):
        ee_pos = TcpPos[:3] 
        ee_rotvec = TcpPos[3:6]
        ee_quat = self.rotvec2quat(ee_rotvec)
        return torch.tensor(ee_pos).clone().detach(), ee_quat.clone().detach()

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

        # start polymetis
        robot = RobotInterface(
            ip_address="localhost",
        )

        # 0.04162008114028396, -0.19826458111314524, -0.01990020486871322, -2.4732269941140346, -0.01307073642274261, 2.30396583422025, 0.8480939705504309 y轴平行
        # 0.0454,  0.0577, -0.0382, -2.1812,  0.0024,  2.2387, -0.7798 x轴平行
        # -0.0050,  0.0876, -0.5652, -2.7091,  0.1521,  2.8106, -1.4864 pushT
        home = [0.0454,  0.0577, -0.0382, -2.1812,  0.0024,  2.2387, -0.7798]
        robot.set_home_pose(torch.tensor(home))
        
        try:
            if self.verbose:
                print(f"[FrankaPositionalController] Connect to Franka Research 3")

            # set parameters
            # if self.tcp_offset_pose is not None:
            #     DianaApi.setDefaultActiveTcpPose(self.tcp_offset_pose, robot_ip)
            # if self.payload_info is not None:
            #     assert DianaApi.setActiveTcpPayload(self.payload_info, robot_ip)

            # init
            if self.init_joints:
                start_time = time.monotonic()
                while time.monotonic() - start_time < 5.0:
                    robot.go_home()
                    break
                else:
                    raise TimeoutError("关节初始化超时")
                init_pose = self.getTcpPos(*robot.get_ee_pose())
                init_duration = 0.1
            elif self.pose_init:
                init_pose = [0.344, -0.286, 0.032, 0, 0, 0]
                init_duration = 5
            else:
                init_pose = self.getTcpPos(*robot.get_ee_pose())
                init_duration = 0.1
            init = {
            'cmd': Command.SERVOL.value,
            'target': np.array(init_pose, dtype=np.float64),
            'duration': init_duration,
            }
            self.input_queue.put(init)

            robot.start_cartesian_impedance()
                    
            # main loop
            dt = 1. / self.frequency
            curr_pose = self.getTcpPos(*robot.get_ee_pose())
            print("curr_pose:", curr_pose)
            curr_pose = np.array(curr_pose)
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
                # print("pose_command: ", pose_command)
                next_ee_pose, next_ee_quat = self.splitTcpPos(pose_command)
                # print("next_ee_pose: ", next_ee_pose)
                try:
                    robot.update_desired_ee_pose(position=next_ee_pose.to(torch.float32), orientation=next_ee_quat.to(torch.float32))
                except: 
                    robot.start_cartesian_impedance()
                    robot.update_desired_ee_pose(position=next_ee_pose.to(torch.float32), orientation=next_ee_quat.to(torch.float32))
                
                # update robot state
                state = dict()
                for key in self.receive_keys:
                    if key == 'TcpPos':
                        tcpPos = self.getTcpPos(*robot.get_ee_pose())
                        # print(tcpPos)
                        state[key] = np.array(tcpPos) 
                    elif key == "JointPos":
                        jointPos = [0.0] * self.joint_num
                        jointPos = robot.get_joint_positions()
                        state[key] = np.array(jointPos)
                    elif key == "JointAngularVel":
                        # jointAngularVel = [0.0] * self.joint_num
                        jointAngularVel = robot.get_joint_velocities()
                        state[key] = np.array(jointAngularVel)
                    # elif key == 'TcpPosVel': //TODO: Add jacobian matrix calculation
                    #     # matrix_jacobi =[0] * 6 * self.joint_num
                    #     matrix_jacobi = robot.get_jacobian()
                    #     state[key] = np.array(self.calculate_velocity(np.array(matrix_jacobi).reshape(6, self.joint_num), np.array(jointAngularVel)))
                    elif key == 'TargetTCPPose':
                        if target_pose is not None:
                            state[key] = np.array(target_pose)
                    elif key == 'Paused': ## TODO: Not been used, maybe delete
                        state[key] = np.array(self.paused)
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
                        target_pose = command['target']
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
                            print("[FrankaPositionalController] New pose target:{} duration:{}s".format(
                                target_pose, duration))
                    elif cmd == Command.SCHEDULE_WAYPOINT.value:
                        target_pose = command['target']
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
                        print("[FrankaPositionalController] Joint reset...")
                        start_time = time.monotonic()
                        while time.monotonic() - start_time < 5.0:
                            robot.go_home()
                            break
                        else:
                            raise TimeoutError("关节初始化超时")
                        self.paused = False
                        robot.start_cartesian_impedance()
                        print("[FrankaPositionalController] Joint reset finished")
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
                    print(f"[FrankaPositionalController] Actual frequency {1/(time.perf_counter() - t_start)}")

        finally:
            # manditory cleanup
            # decelerate

            # terminate
            # rtde_c.stopScript()
            # robot_interface.close()
            self.ready_event.set()

            if self.verbose:
                print(f"[FrankaPositionalController] Disconnected from robot")
