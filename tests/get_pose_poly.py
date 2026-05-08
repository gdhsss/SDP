import torch
import numpy as np
from polymetis import RobotInterface
from scipy.spatial.transform import Rotation as R


def getTcpPos(ee_pos, ee_quat):
        rotation = R.from_quat(ee_quat)
        rot_vec = rotation.as_rotvec()
        rot_vec = torch.tensor(rot_vec)
        TcpPos = torch.cat((ee_pos, rot_vec), dim=0)
        return TcpPos

def quaternion_to_rotation_vector(quaternion):
    # Create a Rotation object from the quaternion
    rotation = R.from_quat(quaternion)
    
    # Convert to a rotation vector
    rotation_vector = rotation.as_rotvec()
    
    return rotation_vector

if __name__ == "__main__":
    # Initialize robot interface
    robot = RobotInterface(
        ip_address="localhost",
    )

    # robot.set_home_pose(torch.tensor([0.04162008114028396,
    #     -0.19826458111314524,
    #     -0.01990020486871322,
    #     -2.4732269941140346,
    #     -0.01307073642274261,
    #     2.30396583422025,
    #     0.8480939705504309]))

    # Reset
    # robot.go_home()

    pose = getTcpPos(*robot.get_ee_pose())
    print("Current ee pose:" ,pose)

    joint = robot.get_joint_positions()
    print("Current joint positon: ", joint)

    # Get ee pose
    ee_pos, ee_quat = robot.get_ee_pose()
    print(f"Current ee position: {ee_pos}")
    print(f"Current ee orientation: {ee_quat}  (xyzw)")
    print(quaternion_to_rotation_vector(ee_quat))

    # 给定的四元数

    # 创建一个旋转对象
    rotation = R.from_quat(ee_quat)

    # 获取旋转向量
    oulajiao = rotation.as_euler('xyz', degrees=True)

    # 打印每个轴的旋转角度
    print(f"X轴旋转角度: {oulajiao[0]:.6f}°")
    print(f"Y轴旋转角度: {oulajiao[1]:.6f}°")
    print(f"Z轴旋转角度: {oulajiao[2]:.6f}°")
    print(oulajiao)
    

    # # Command robot to ee xyz position
    # ee_pos_desired = torch.Tensor([0.5369, 0.0242, 0.3541])
    # print(f"\nMoving ee pos to: {ee_pos_desired} ...\n")
    # state_log = robot.move_to_ee_pose(
    #     position=ee_pos_desired, orientation=None, time_to_go=2.0
    # )

###
# Current ee position: tensor([0.5369, 0.0242, 0.3541])
# Current ee orientation: tensor([ 9.2390e-01,  3.8262e-01, -6.0970e-04, -7.1431e-05])  (xyzw)
###    




    

    # # Get updated ee pose
    # ee_pos, ee_quat = robot.get_ee_pose()
    # print(f"New ee position: {ee_pos}")
    # print(f"New ee orientation: {ee_quat}  (xyzw)")