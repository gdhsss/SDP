"""
Usage:
(robodiff)$ python demo_real_robot_poly.py -o <demo_save_dir> -g -j
Robot movement:
Move your SpaceMouse to move the robot EEF (locked in xy plane).
Press SpaceMouse right button to control gripper.
Press SpaceMouse left button to go home.

Recording control:
Click the opencv window (make sure it's in focus).
Press "C" to start recording.
Press "S" to stop recording.
Press "Q" to exit program.
Press "Backspace" to delete the previously recorded episode.
"""

# %%
import time
from multiprocessing.managers import SharedMemoryManager
import click
import cv2
import numpy as np
import scipy.spatial.transform as st
from diffusion_policy.real_world.real_env_franka_poly import RealEnv
from diffusion_policy.real_world.spacemouse_shared_memory import Spacemouse
from diffusion_policy.common.precise_sleep import precise_wait
from diffusion_policy.real_world.keystroke_counter import (
    KeystrokeCounter, Key, KeyCode
)

@click.command()
@click.option('--output', '-o', required=True, help="Directory to save demonstration dataset.")
@click.option('--robot_ip', '-ri', default="192.168.10.75", required=False, help="UR5's IP address e.g. 192.168.0.204")
@click.option('--vis_camera_idx', default=0, type=int, help="Which RealSense camera to visualize.")
@click.option('--init_joints', '-j', is_flag=True, default=False, help="Whether to initialize robot joint configuration in the beginning.")
@click.option('--init_pose', '-p', is_flag=True, default=False, help="Whether to initialize robot position configuration in the beginning.")
@click.option('--frequency', '-f', default=10, type=float, help="Control frequency in Hz.")
@click.option('--command_latency', '-cl', default=0.01, type=float, help="Latency between receiving SapceMouse command to executing on Robot in Sec.")
@click.option('--gripper_active', '-g', is_flag=True, default=False, help="Whether to activate the gripper.")
def main(output, robot_ip, vis_camera_idx, init_joints, init_pose, frequency, command_latency, gripper_active):
    dt = 1/frequency
    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, \
            Spacemouse(shm_manager=shm_manager) as sm, \
            RealEnv(
                output_dir=output, 
                robot_ip=robot_ip, 
                # recording resolution
                obs_image_resolution=(1280,720),
                frequency=frequency,
                init_joints=init_joints,
                init_pose = init_pose,
                gripper_active=gripper_active,
                enable_multi_cam_vis=True,
                record_raw_video=True,
                # number of threads per camera view for video recording (H.264)
                thread_per_video=3,
                # video recording quality, lower is better (but slower).
                video_crf=21,
                shm_manager=shm_manager
            ) as env:
            cv2.setNumThreads(1)
            # realsense exposure
            env.realsense.set_exposure(exposure=120, gain=0)
            # realsense white balance
            env.realsense.set_white_balance(white_balance=5900)

            # 调整机械臂初始位置
            # 0.4555,  0.0096,  0.3678, -2.8778,  1.2431, -0.0354   夹爪与y轴方向平行
            # 0.5411, 0.0041, 0.3636, 2.9021, 1.2024, -0.0003   夹爪与x轴方向平行
            # 0.3367, -0.2308,  0.2071,  2.8860,  1.1788,  0.0309   针对pushT任务
            home = [0.5411, 0.0041, 0.3636, 2.9021, 1.2024, -0.0003]

            sleep_time = 1.0
            if init_pose or init_joints:
                sleep_time = 5.0

            time.sleep(sleep_time)
            print('Ready!')
            state = env.get_robot_state()
            target_pose = state['TargetTCPPose']
            # print("target pose: ", target_pose)
            # target_pose = [0.0] * 6
            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            is_recording = False
            gripper_state = -1
            last_reset = False
            last_grasp = False
            while not stop:
                # calculate timing
                t_cycle_end = t_start + (iter_idx + 1) * dt
                t_sample = t_cycle_end - command_latency
                t_command_target = t_cycle_end + dt

                # pump obs
                obs = env.get_obs()

                # get spacemouse state
                paused = state['Paused']

                # handle key presses
                press_events = key_counter.get_press_events()
                for key_stroke in press_events:
                    if key_stroke == KeyCode(char='q'):
                        # Exit program
                        stop = True
                    elif key_stroke == KeyCode(char='c'):
                        # Start recording
                        env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                        key_counter.clear()
                        is_recording = True
                        print('Recording!')
                    elif key_stroke == KeyCode(char='s'):
                        # Stop recording
                        env.end_episode()
                        key_counter.clear()
                        is_recording = False
                        print('Stopped.')
                    elif key_stroke == Key.backspace:
                        # Delete the most recent recorded episode
                        if click.confirm('Are you sure to drop an episode?'):
                            env.drop_episode()
                            key_counter.clear()
                            is_recording = False
                        # delete
                stage = key_counter[Key.space]

                # visualize
                vis_img = obs[f'camera_{vis_camera_idx}'][-1,:,:,::-1].copy()
                episode_id = env.replay_buffer.n_episodes
                text = f'Episode: {episode_id}, Stage: {stage}'
                if is_recording:
                    text += ', Recording!'
                cv2.putText(
                    vis_img,
                    text,
                    (10,30),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=1,
                    thickness=2,
                    color=(255,255,255)
                )

                cv2.imshow('default', vis_img)
                cv2.pollKey()

                precise_wait(t_sample)
                # get teleop command
                sm_state = sm.get_motion_state_transformed()
                # print("spacemouse: ", sm_state)

                # gripper_state = -1
                reset = False
                current_grasp = sm.is_button_pressed(0)
                if current_grasp and not last_grasp:
                    # gripper_state = 1
                    gripper_state *= -1

                # Press button 1 to reset target pose, the robot arm will go to the initial pose.
                # If the attribute of robot.go_home() change, please change the target pose
                current_reset = sm.is_button_pressed(1)
                # 检测上升沿触发
                if current_reset and not last_reset:
                    print("current: ", obs['robot_eef_pose'])
                    reset = True
                    paused = True
                    target_pose = home.copy()
                    
                else:
                    reset = False
                # 更新按钮状态记录
                last_reset = current_reset
                last_grasp = current_grasp

                # sm_state[2] = 0 # disable z axis
                sm_state[3:] = [0, 0, 0] # disable rotation axes x, y, z

                # if paused, disable all motion
                if paused:
                    sm_state[:] = 0

                dpos = sm_state[:3] * (env.max_pos_speed / frequency) * 0.5
                drot_xyz = sm_state[3:] * (env.max_rot_speed / frequency) 
                    
                # if not sm.is_button_pressed(0):
                #     # translation mode
                #     drot_xyz[:] = 0
                # else:
                #     dpos[:] = 0
                # if not sm.is_button_pressed(1):
                #     # 2D translation mode
                #     dpos[2] = 0

                drot = st.Rotation.from_euler('xyz', drot_xyz)
                target_pose[:3] += dpos
                target_pose[3:] = (drot * st.Rotation.from_rotvec(
                    target_pose[3:])).as_rotvec()
                # target_pose[:2] = np.clip(target_pose[:2], [0.33, -0.24], [0.72, 0.18])

                # Z axis limitation: 
                target_pose[2] = min(target_pose [2], 0.3679)
                target_pose[2] = max(target_pose[2], 0.1979)

                target_pose[0] = max(target_pose[0], 0.33)
                
                if gripper_active:
                    action = np.concatenate([target_pose, [gripper_state]])
                else:
                    action = target_pose

                # execute teleop command
                env.exec_actions(
                    actions=[action], 
                    timestamps=[t_command_target-time.monotonic()+time.time()],
                    stages=[stage],
                    reset=reset)
                precise_wait(t_cycle_end)
                iter_idx += 1

# %%
if __name__ == '__main__':
    main()
