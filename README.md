## Autonomous Robotic Pick & Place (ur5e Arm)

A ROS 2-based autonomous pick-and-place system integrating robotic manipulation, 
motion planning, perception, and object interaction in a simulated environment.

### Demonstration

<div align="center">
  <iframe width="560" height="315" src="https://www.youtube.com/embed/osObaPT1Zvg?si=hWTqRxpB9IpqkLmH" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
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
