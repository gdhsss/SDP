import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import serial
import queue
import time
import enum
import multiprocessing as mp
from sensor_msgs.msg import Joy
from diffusion_policy.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from multiprocessing.managers import SharedMemoryManager
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer
import rospy
import actionlib
from franka_gripper.msg import GraspActionGoal, GraspAction, GraspGoal
from franka_gripper.msg import MoveAction, MoveGoal

class Command(enum.Enum):
    CLOSE = 1
    OPEN = -1

class GripperControl(mp.Process):
    def __init__(self, shm_manager: SharedMemoryManager,frequency=10):
        super().__init__()

        example = {
            'cmd': Command.CLOSE.value,
        }

        input_queue = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            put_desired_frequency=frequency
        )

        self.input_queue = input_queue
        self.last_cmd = None  # 记录上一次的指令

        self.stop_event = mp.Event()
        self.ready_event = mp.Event()


    # ========= launch method ===========
    def start(self, wait=True, put_start_time=None):
        self.put_start_time = put_start_time
        super().start()
        if wait:
            self.start_wait()
    
    def stop(self, wait=True):
        self.stop_event.set()
        if wait:
            self.stop_wait()

    def start_wait(self):
        self.ready_event.wait()
    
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

    # ========= user API ===========
    
    def init(self):
        rospy.init_node('gripper_client')

        # 创建client客户端
        close_client = actionlib.SimpleActionClient('/franka_gripper/grasp', GraspAction)
        rospy.loginfo("Waiting for the action server to start...")
        close_client.wait_for_server()
        # 创建move_client客户端
        open_client = actionlib.SimpleActionClient('/franka_gripper/move', MoveAction)
        rospy.loginfo("Waiting for /franka_gripper/move action server...")
        open_client.wait_for_server()

        return close_client, open_client

    def close_gripper(self, client):
        # 定义抓取目标
        goal = GraspGoal()
        goal.width = 0.001  # 夹爪目标宽度（单位：米）
        goal.epsilon.inner = 0.1  # 允许的内误差（单位：米）
        goal.epsilon.outer = 0.1 # 允许的外误差（单位：米）
        goal.speed = 0.1  # 夹爪闭合速度（单位：米/秒）
        goal.force = 10.0  # 夹爪施加的力（单位：牛顿）

        # 发送抓取目标
        rospy.loginfo("Close gripper")
        client.send_goal(goal)
        client.wait_for_result()

    def open_gripper(self, client):
        # 设置打开目标
        goal = MoveGoal()
        goal.width = 0.08  # 打开到目标宽度（单位：米）
        goal.speed = 0.1  # 打开速度（单位：米/秒）

        # 发送目标并等待结果
        rospy.loginfo("Open gripper")
        client.send_goal(goal)
        client.wait_for_result()

    def grasp_control(self, grasp_state):
        # print("grasp_state: ", grasp_state)
        if grasp_state:
            input = {
            "cmd": Command.CLOSE.value
            }
        else:
            input = {
            "cmd": Command.OPEN.value
            }
        self.input_queue.put(input)


    def run(self):
        try:
            close_client, open_client = self.init()
            self.ready_event.set()
            # Intialize
            input = {
                "cmd": Command.OPEN.value
            }
            self.input_queue.put(input)
            while not self.stop_event.is_set():
                try:
                    grasp_state = self.input_queue.get()
                    current_cmd = grasp_state["cmd"]
                    # print(grasp_state["cmd"])
                    if current_cmd != self.last_cmd:
                        if current_cmd == Command.CLOSE.value:
                            self.close_gripper(close_client)
                        elif current_cmd == Command.OPEN.value:
                            self.open_gripper(open_client)
                    
                        self.last_cmd = current_cmd  # 更新记录
                except Empty:
                    pass
                time.sleep(0.1) 

        except rospy.ROSInterruptException:
            pass

        finally:
            rospy.signal_shutdown("Gripper client finished.")