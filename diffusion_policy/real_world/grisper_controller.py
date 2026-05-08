import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import serial
import queue
import time
import enum
from diffusion_policy.DianaApi import DianaApi
import multiprocessing as mp
from sensor_msgs.msg import Joy
from diffusion_policy.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from multiprocessing.managers import SharedMemoryManager
from diffusion_policy.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer


class Command(enum.Enum):
    CLOSE = -1
    OPEN = 1

class GripperControl(mp.Process):
    def __init__(self, shm_manager: SharedMemoryManager,frequency=10, port='/dev/ttyUSB0', baudrate=115200, timeout=1):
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
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None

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
    
    def connect(self):
        try:
            self.ser = serial.Serial(self.port, baudrate=self.baudrate, bytesize=serial.EIGHTBITS, 
                                     parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE, timeout=self.timeout)
            if self.ser.is_open:
                print(f"串口 {self.port} 打开成功")
            else:
                print(f"串口 {self.port} 打开失败")
        except Exception as e:
            print(f"串口打开失败: {e}")
    
    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print(f"串口 {self.port} 已关闭")

    def send_command(self, command, retries=3):
        attempt = 0
        while attempt < retries:
            try:
                if self.ser and self.ser.is_open:
                    self.ser.write(command)
                    # 假设这里有读取返回值的逻辑
                    response = self.ser.read(10)  # 根据需要读取适当长度的数据
                    return response
                else:
                    print("串口未打开")
                    return None
            except Exception as e:
                print(f"发送指令失败: {e}")
                attempt += 1
                time.sleep(0.1)  # 重试前的等待时间
        return None

    def calculate_checksum(self, data):
        # 实现校验和计算
        return sum(data) & 0xFF

    def release(self):
        # 实现抓取操作
        command = [0xEB, 0x90, 0x01, 0x03, 0x11, 0xF4, 0x01, 0x0A]
        checksum = self.calculate_checksum(command[2:])
        command.append(checksum)
        response = self.send_command(bytes(command))
        #print(f"接收到的应答: {response}")

    def grab(self):
        # 实现释放操作
        command = [0xEB, 0x90, 0x01, 0x05, 0x10, 0xF4, 0x01, 0x64, 0x00, 0x6F]
        checksum = self.calculate_checksum(command[2:])
        command.append(checksum)
        response = self.send_command(bytes(command))
        # print(f"接收到的应答: {response}")

    def grasp_control(self, grasp_state):
        print("grasp_state: ", grasp_state)
        if grasp_state:
            input = {
            "cmd": Command.OPEN.value
            }
        else:
            input = {
            "cmd": Command.CLOSE.value
            }
        self.input_queue.put(input)


    def run(self):
        try:
            self.connect()
            self.ready_event.set()
            # Intialize
            input = {
                "cmd": Command.CLOSE.value
            }
            self.input_queue.put(input)
            while not self.stop_event.is_set():
                try:
                    grasp_state = self.input_queue.get()
                    # print(grasp_state["cmd"])
                    if grasp_state["cmd"] == Command.CLOSE.value:
                        self.grab()
                    elif grasp_state["cmd"] == Command.OPEN.value:
                        self.release()
                except Empty:
                    pass
                time.sleep(0.01) 


        except rospy.ROSInterruptException:
            pass
        finally:
        # 退出时关闭串口连接
            self.disconnect()