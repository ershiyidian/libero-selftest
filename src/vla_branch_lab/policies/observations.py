"""Raw LIBERO to released QueST input names; independent of torch imports."""
OBSERVATIONS = {
    "agentview_rgb": "agentview_image", "eye_in_hand_rgb": "robot0_eye_in_hand_image",
    "joint_states": "robot0_joint_pos", "ee_pos": "robot0_eef_pos",
    "gripper_states": "robot0_gripper_qpos",
}
