## Autonomous Robotic Pick & Place (ur5e Arm)

A ROS 2-based autonomous pick-and-place system integrating robotic manipulation, 
motion planning, perception, and object interaction in a simulated environment.

### Demonstration

<div align="center">

[![Pick and Place Demonstration](https://img.youtube.com/vi/osObaPT1Zvg/maxresdefault.jpg)](https://www.youtube.com/watch?v=osObaPT1Zvg)

*Autonomous Pick-and-Place Demonstration — UR5e (Click for full vid)*


</div>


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
