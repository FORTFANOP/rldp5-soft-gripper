## Autonomous Robotic Pick & Place (ur5e Arm)

A ROS 2-based autonomous pick-and-place system integrating robotic manipulation, 
motion planning, perception, and object interaction in a simulated environment.

### Demonstration

<!-- Replace with your actual video URL -->
<video src="https://youtu.be/osObaPT1Zvg?si=3fKatMAKCKFCOu_T" width="100%" controls>
  Your browser does not support embedded videos.
</video>


### Overview

The project implements an autonomous pick-and-place pipeline using a 
robotic manipulator. The system integrates:

- **Universal Robots UR5e** Robotic arm simulation in Gazebo.
- **MoveIt 2** for IK, trajectory planning, 
  and collision-aware motion execution.
- **Unitree L2** LiDAR was used for point-cloud acquisition to detect object location
- Automated object approach, grasping, transportation, 
  and placement. (https://github.com/PasFar/runtime_link_attacher was used for simulating grasping, for simplicity)

---

`ROS 2` · `Gazebo Sim` · `MoveIt 2` · `Python` · `C++` · `URDF` · `LiDAR`

---
