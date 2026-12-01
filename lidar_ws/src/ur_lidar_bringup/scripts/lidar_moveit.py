#!/usr/bin/python3

import copy
import os
from pathlib import Path
import re
import sys
import time
import traceback
import yaml

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
)

from std_msgs.msg import String
from geometry_msgs.msg import Pose, PoseStamped, Quaternion
from moveit_msgs.msg import (
    AttachedCollisionObject,
    CollisionObject,
    PlanningScene,
)
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive

from moveit.utils import create_params_file_from_dict
from moveit.planning import MoveItPy, PlanRequestParameters
from moveit_configs_utils import MoveItConfigsBuilder

from runtime_link_attacher.srv import AttachLink, DetachLink


# =========================================================
# CONFIGURATION
# =========================================================

PREGRASP_CLEARANCE = 0.15  # 15 cm above the detected box top
# The tool flange (tool0) now points DOWN at the box, so this is the gap
# between the flange face and the box top at the moment of "welding".
# Must stay > 0, otherwise MoveIt sees the flange touching the box
# (a collision) before the box is attached.
GRASP_CLEARANCE = 0.01     # 1 cm above the detected box top

# Height of the tool above the box top while carrying the box. The box
# hangs below the tool, so its bottom is lifted by about this much too.
CARRY_CLEARANCE = 0.15

# Release the box this far above its resting height, so it is never
# pressed into the floor (it drops a few millimetres when detached).
PLACE_DROP_HEIGHT = 0.005

# Orientation of tool0 for every Cartesian goal: flange pointing straight
# down. This is a 180 degree rotation about the world X axis, written as a
# quaternion (x, y, z, w) = (sin(pi/2), 0, 0, cos(pi/2)) = (1, 0, 0, 0).
# The identity quaternion (0, 0, 0, 1) would make the flange point UP.
TOOL_DOWN = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)

# Known box size (must match worlds/lidar_test.sdf).
BOX_SIZE = (0.20, 0.20, 0.25)  # x, y, z in metres

# Stationary LiDAR cylinder at the world origin (worlds/lidar_test.sdf).
# The robot base sits on its top face (z = 0.06). The cylinder added to
# MoveIt is 5 mm shorter at the top, so it does not exactly touch the robot
# base; MoveIt would otherwise report base-vs-LiDAR contact as a collision.
LIDAR_RADIUS = 0.08
LIDAR_BOTTOM_Z = -0.06
LIDAR_TOP_Z = 0.055

# IDs of the objects in MoveIt's planning scene.
BOX_OBJECT_ID = "red_box"
LIDAR_OBJECT_ID = "stationary_lidar"

# Planning group and the link whose pose we command.
ARM_GROUP = "ur_manipulator"
TIP_LINK = "tool0"

# Module-level reference to the MoveItPy object. Keeping it here stops
# Python from destroying MoveItPy when main() returns: that destruction
# segfaults (MoveIt bug), so we exit with os._exit() before it can happen.
_MOVEIT_KEEPALIVE = []

# Position of elbow_joint in the group's joint list
# (shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3).
ELBOW_INDEX = 2

# Joint limit MoveIt uses for all joints except the elbow: 2*pi minus the
# 0.15 rad safety margin set in the robot description (safety_pos_margin).
JOINT_LIMIT = 2.0 * np.pi - 0.15

# Goal IK: how many IK solutions to try, and the timeout for each.
IK_ATTEMPTS = 30
IK_TIMEOUT = 0.05  # seconds

# Link MoveIt attaches the box to, and links allowed to touch it.
MOVEIT_ATTACH_LINK = "tool0"
TOUCH_LINKS = ["wrist_3_link", "flange", "tool0"]

# Destination on the opposite side of the robot.
# The default mirrors the detected box's X coordinate.
# Example: detected x = +0.75 m -> destination x = -0.75 m.
MIRROR_DESTINATION_X = True

# Used only when MIRROR_DESTINATION_X is False.
PLACE_X = -0.75
PLACE_Y = 0.0

# Gazebo model/link names.
ROBOT_MODEL = "ur"
ATTACH_LINK = "wrist_3_link"

BOX_MODEL = "obstacle_box"
BOX_LINK = "box_link"

# Runtime link attacher services.
ATTACH_SERVICE = "/runtime_link_attacher/attach"
DETACH_SERVICE = "/runtime_link_attacher/detach"

# Named joint configuration from the MoveIt SRDF.
HOME_CONFIGURATION = "home"


# =========================================================
# LIDAR DETECTION SUBSCRIBER
# =========================================================

class LidarMoveIt(Node):

    def __init__(self):
        super().__init__("lidar_moveit")

        self.latest_pose = None

        self.subscription = self.create_subscription(
            PoseStamped,
            "/detected_box/top_center",
            self.pose_callback,
            10,
        )

        self.get_logger().info(
            "Subscribed to /detected_box/top_center."
        )

    def pose_callback(self, msg):
        self.latest_pose = msg


# =========================================================
# INITIALISE MOVEITPY
# =========================================================

def load_moveit(robot_reader):

    qos = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )

    descriptions = {}

    def receive_urdf(msg):
        descriptions["robot_description"] = msg.data

    def receive_srdf(msg):
        descriptions["robot_description_semantic"] = msg.data

    subscriptions = [
        robot_reader.create_subscription(
            String,
            "/robot_description",
            receive_urdf,
            qos,
        ),
        robot_reader.create_subscription(
            String,
            "/robot_description_semantic",
            receive_srdf,
            qos,
        ),
    ]

    # Wait for robot descriptions.
    deadline = time.monotonic() + 10.0

    while (
        len(descriptions) < 2
        and time.monotonic() < deadline
        and rclpy.ok()
    ):
        rclpy.spin_once(robot_reader, timeout_sec=0.1)

    if len(descriptions) < 2:
        raise RuntimeError(
            f"Could not retrieve robot descriptions: {list(descriptions)}"
        )

    # Load the standard UR configuration.
    config = (
        MoveItConfigsBuilder(
            robot_name="ur",
            package_name="ur_moveit_config",
        )
        .robot_description_semantic(
            Path("srdf") / "ur.srdf.xacro",
            {"name": "ur"},
        )
        .trajectory_execution(
            file_path="config/moveit_controllers.yaml"
        )
        .to_moveit_configs()
        .to_dict()
    )

    # Use descriptions published by the running robot.
    config.update(descriptions)

    # Match the SRDF root name to the running URDF.
    config["robot_description_semantic"], _ = re.subn(
        r'(<robot\b[^>]*\bname=["\'])ur5e(["\'])',
        r'\g<1>ur\g<2>',
        config["robot_description_semantic"],
        count=1,
    )

    # Load MoveItPy-specific configuration.
    config_dir = (
        Path.home()
        / "robotic-arm-project/lidar_ws/src/ur_lidar_bringup/config"
    )

    with open(config_dir / "moveit_py.yaml", "r") as f:
        python_config = yaml.safe_load(f)

    config.update(python_config)

    config["moveit_simple_controller_manager"] = (
        python_config["moveit_simple_controller_manager"]
    )

    params_file = create_params_file_from_dict(config, "/**")

    robot = MoveItPy(
        node_name="moveit_py_lidar",
        launch_params_filepaths=[params_file],
    )

    # Keep references to the subscriptions alive.
    return robot, subscriptions


# =========================================================
# CALL GAZEBO LINK ATTACHER SERVICES
# =========================================================

def call_link_service(
    node,
    service_type,
    service_name,
    parent_link,
    child_link,
):
    """
    Call a runtime_link_attacher service and return its success status.
    """

    client = node.create_client(
        service_type,
        service_name,
    )

    try:
        node.get_logger().info(
            f"Waiting for service {service_name}..."
        )

        if not client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(
                f"Service {service_name} is unavailable. "
                "Check that the Gazebo link-attacher plugin loaded."
            )

        request = service_type.Request()
        request.parent_link = parent_link
        request.child_link = child_link

        node.get_logger().info(
            f"Calling {service_name}: "
            f"{parent_link} -> {child_link}"
        )

        future = client.call_async(request)
        deadline = time.monotonic() + 10.0

        while (
            not future.done()
            and time.monotonic() < deadline
            and rclpy.ok()
        ):
            rclpy.spin_once(node, timeout_sec=0.1)

        if not future.done():
            raise RuntimeError(
                f"Timed out waiting for {service_name}."
            )

        response = future.result()

        if response is None:
            raise RuntimeError(
                f"No response received from {service_name}."
            )

        if not response.success:
            node.get_logger().error(
                f"{service_name} failed: {response.message}"
            )
            return False

        node.get_logger().info(
            f"{service_name} succeeded: {response.message}"
        )

        return True

    finally:
        node.destroy_client(client)


def attach_box(node):
    """
    Attach the Gazebo box to the robot's wrist_3_link.
    """

    parent_link = f"{ROBOT_MODEL}::{ATTACH_LINK}"
    child_link = f"{BOX_MODEL}::{BOX_LINK}"

    print("\nAttaching box to the robot in Gazebo...")

    success = call_link_service(
        node,
        AttachLink,
        ATTACH_SERVICE,
        parent_link,
        child_link,
    )

    if success:
        print("Box attached successfully.")

    return success


def detach_box(node):
    """
    Detach the Gazebo box from the robot's wrist_3_link.
    """

    parent_link = f"{ROBOT_MODEL}::{ATTACH_LINK}"
    child_link = f"{BOX_MODEL}::{BOX_LINK}"

    print("\nDetaching box in Gazebo...")

    success = call_link_service(
        node,
        DetachLink,
        DETACH_SERVICE,
        parent_link,
        child_link,
    )

    if success:
        print("Box detached successfully.")

    return success


# =========================================================
# MOVEIT PLANNING SCENE (WHAT MOVEIT KNOWS ABOUT THE WORLD)
# =========================================================
#
# MoveIt only avoids things it knows about: the robot's own links (from the
# URDF/SRDF) plus the objects in its "planning scene". Gazebo's world is
# invisible to it. So we describe the box and the LiDAR to MoveIt here.
#
# There are two separate MoveIt instances running:
#   * this script's MoveItPy, which does the actual planning, and
#   * the move_group node started by the launch file, which drives RViz.
# Each has its own planning scene, so every change is applied to both:
# MoveItPy's for correct planning, move_group's so RViz shows it.

def make_box_object(box_x, box_y, box_top_z):
    """Collision box at the detected position, in the world frame."""

    obj = CollisionObject()
    obj.header.frame_id = "world"
    obj.id = BOX_OBJECT_ID

    shape = SolidPrimitive()
    shape.type = SolidPrimitive.BOX
    shape.dimensions = list(BOX_SIZE)

    pose = Pose()
    pose.position.x = box_x
    pose.position.y = box_y
    # A box primitive's pose is its centre, so go half a height down
    # from the detected top surface.
    pose.position.z = box_top_z - BOX_SIZE[2] / 2.0
    pose.orientation.w = 1.0

    obj.primitives = [shape]
    obj.primitive_poses = [pose]
    obj.operation = CollisionObject.ADD
    return obj


def make_lidar_object():
    """Collision cylinder for the stationary LiDAR under the robot."""

    obj = CollisionObject()
    obj.header.frame_id = "world"
    obj.id = LIDAR_OBJECT_ID

    shape = SolidPrimitive()
    shape.type = SolidPrimitive.CYLINDER
    height = LIDAR_TOP_Z - LIDAR_BOTTOM_Z
    # Cylinder dimensions are [height, radius].
    shape.dimensions = [height, LIDAR_RADIUS]

    pose = Pose()
    pose.position.z = (LIDAR_TOP_Z + LIDAR_BOTTOM_Z) / 2.0
    pose.orientation.w = 1.0

    obj.primitives = [shape]
    obj.primitive_poses = [pose]
    obj.operation = CollisionObject.ADD
    return obj


def make_box_attach_msg(attach):
    """
    Attach (attach=True) or detach (attach=False) the box in MoveIt.

    Attaching with only the object id and no shapes tells MoveIt to take
    the box that is already in the world and rigidly fix it to the link at
    its current relative pose; the same "weld" Gazebo performs. From then
    on MoveIt moves the box with the arm and checks it for collisions with
    the world and with the robot (except the touch_links).

    Detaching puts the box back into the world where it currently is, so
    later motions (return home) avoid the placed box.
    """

    aco = AttachedCollisionObject()
    aco.link_name = MOVEIT_ATTACH_LINK
    aco.object.id = BOX_OBJECT_ID
    aco.object.header.frame_id = "world"

    if attach:
        aco.object.operation = CollisionObject.ADD
        aco.touch_links = TOUCH_LINKS
    else:
        aco.object.operation = CollisionObject.REMOVE

    return aco


def sync_move_group_scene(node, collision_objects=(), attached_objects=()):
    """
    Send the same change to move_group so RViz displays it.

    Not required for planning (MoveItPy plans with its own scene), so a
    failure here only produces a warning.
    """

    client = node.create_client(ApplyPlanningScene, "/apply_planning_scene")

    try:
        if not client.wait_for_service(timeout_sec=2.0):
            node.get_logger().warning(
                "move_group's /apply_planning_scene is unavailable; "
                "RViz will not show the collision objects."
            )
            return

        request = ApplyPlanningScene.Request()
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.world.collision_objects = list(collision_objects)
        scene.robot_state.attached_collision_objects = list(attached_objects)
        request.scene = scene

        future = client.call_async(request)
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)

        if not future.done() or not future.result().success:
            node.get_logger().warning(
                "move_group did not apply the planning-scene update."
            )
    finally:
        node.destroy_client(client)


def add_world_objects(robot, node, box_x, box_y, box_top_z):
    objects = [make_box_object(box_x, box_y, box_top_z), make_lidar_object()]

    psm = robot.get_planning_scene_monitor()
    for obj in objects:
        psm.process_collision_object(obj)

    sync_move_group_scene(node, collision_objects=objects)
    print("\nAdded the box and the LiDAR to MoveIt's planning scene.")


def set_box_attached_in_moveit(robot, node, attach):
    aco = make_box_attach_msg(attach)

    psm = robot.get_planning_scene_monitor()
    psm.process_attached_collision_object(aco)

    sync_move_group_scene(node, attached_objects=[aco])
    print(
        "MoveIt: box "
        + ("attached to " + MOVEIT_ATTACH_LINK if attach else "detached")
        + "."
    )


def unwrap_towards(q, reference):
    """Shift each angle by k*2*pi to be as close as possible to reference."""

    q = np.array(q, dtype=float)

    for i in range(len(q)):
        if i == ELBOW_INDEX:
            continue  # elbow range is only +-pi: no equivalent value exists

        k = np.round((reference[i] - q[i]) / (2.0 * np.pi))
        shifted = q[i] + k * 2.0 * np.pi

        if abs(shifted) <= JOINT_LIMIT:
            q[i] = shifted

    return q


def solve_goal_state(robot, target):
    """
    Turn a Cartesian target for tool0 into a joint configuration.

    Why not just give OMPL the pose? OMPL then has to find joint goals
    itself, by sampling IK with a very short (5 ms) timeout. For the place
    pose on the far side of the robot that often fails ("Unable to sample
    any valid states for goal tree"), most reliably with the box attached.

    So we solve IK here, many times from different seeds, throw away every
    solution that collides (with itself, the world, or the attached box),
    and keep the one closest to the current joint values. Closest = least
    joint motion, which also avoids needless wrist flips and contortions.
    The planner then gets an exact joint-space goal.
    """

    if target.header.frame_id != "world":
        raise ValueError("Targets must be expressed in the 'world' frame.")

    rng = np.random.default_rng()

    with robot.get_planning_scene_monitor().read_only() as scene:
        start = scene.current_state
        start_q = np.asarray(start.get_joint_group_positions(ARM_GROUP))

        best_state = None
        best_distance = float("inf")

        for attempt in range(IK_ATTEMPTS):
            # A copy of the current state keeps any attached box, so the
            # collision check below includes the box.
            candidate = copy.deepcopy(start)

            # First attempt: seed IK from the current joints (gives the
            # nearest solution if IK converges). Afterwards: random seeds,
            # to discover the other arm configurations.
            if attempt > 0:
                seed = rng.uniform(-np.pi, np.pi, size=start_q.shape)
                candidate.set_joint_group_positions(ARM_GROUP, seed)

            if not candidate.set_from_ik(
                ARM_GROUP, target.pose, TIP_LINK, IK_TIMEOUT
            ):
                continue

            candidate.update()

            if scene.is_state_colliding(
                robot_state=candidate,
                joint_model_group_name=ARM_GROUP,
                verbose=False,
            ):
                continue

            q = np.asarray(candidate.get_joint_group_positions(ARM_GROUP))

            # Most UR joints can turn +-2*pi, so every angle has two
            # equivalent values (e.g. -0.18 and 6.10 rad are the same
            # physical position). IK may return either one; the far one
            # makes the arm spin almost a full turn for nothing. Shift
            # each joint by a multiple of 2*pi to the value nearest the
            # current one, if that stays inside the joint's limits.
            q = unwrap_towards(q, start_q)
            candidate.set_joint_group_positions(ARM_GROUP, q)
            candidate.update()

            # A UR arm has up to 8 IK solutions for one tool pose
            # (shoulder left/right, elbow up/down, wrist flipped or not).
            # Keep only "elbow up" (elbow_joint > 0 in the UR convention),
            # so the arm reaches over and down onto the box instead of
            # folding low near the floor.
            if q[ELBOW_INDEX] <= 0.0:
                continue

            distance = float(np.sum(np.abs(q - start_q)))

            if distance < best_distance:
                best_state = candidate
                best_distance = distance

    if best_state is not None:
        print(
            "Goal joint values: "
            + ", ".join(f"{v:.2f}" for v in
                        best_state.get_joint_group_positions(ARM_GROUP))
        )

    return best_state


def make_tool_target(x, y, z):
    """tool0 goal in the world frame, flange pointing down."""

    target = PoseStamped()
    target.header.frame_id = "world"
    target.pose.position.x = x
    target.pose.position.y = y
    target.pose.position.z = z
    target.pose.orientation = TOOL_DOWN
    return target


def set_start_to_scene_state(robot, arm):
    """
    Plan from the planning scene's current state.

    The scene's state contains the attached box as well as the joint
    values, so the planner checks the box too.
    """

    with robot.get_planning_scene_monitor().read_only() as scene:
        arm.set_start_state(robot_state=scene.current_state)


# =========================================================
# PLAN AND OPTIONALLY EXECUTE A POSE
# =========================================================

def plan_and_execute(
    robot,
    arm,
    target,
    description,
):
    """
    Plan to a Cartesian pose and ask for confirmation before execution.

    Returns True only when the trajectory was successfully executed.
    """

    print(f"\nPlanning: {description}")

    goal_state = solve_goal_state(robot, target)

    if goal_state is None:
        print(
            "No collision-free IK solution found for this pose. "
            "The robot was not commanded to move."
        )
        return False

    set_start_to_scene_state(robot, arm)
    arm.set_goal_state(robot_state=goal_state)

    # Give OMPL more time and more attempts to find a solution.
    plan_params = PlanRequestParameters(robot, "ompl")
    plan_params.planning_pipeline = "ompl"
    plan_params.planner_id = "RRTConnectkConfigDefault"
    plan_params.planning_time = 15.0
    plan_params.planning_attempts = 10

    result = None

    for attempt in range(1, 4):
        print(
            f"\nPlanning attempt {attempt}/3 "
            f"(up to 15 seconds, 10 planner attempts)..."
        )

        result = arm.plan(
            single_plan_parameters=plan_params
        )

        if result:
            print(f"Planning succeeded on request {attempt}/3.")
            break

        print(f"Request {attempt}/3 failed.")

    if not result:
        print("Planning failed after 3 requests.")
        return False

    if not result:
        print(f"PLANNING FAILED: {description}")
        print("The robot was not commanded to move.")
        return False

    print(f"\nSuccessfully planned: {description}")
    print("Review the planned trajectory in RViz.")

    try:
        confirmation = input(
            f"\nExecute '{description}'? Type 'y' to proceed: "
        ).strip().lower()

    except (KeyboardInterrupt, EOFError):
        print("\nExecution cancelled.")
        return False

    if confirmation != "y":
        print("Execution cancelled.")
        return False

    print("\nExecuting trajectory...")

    success = robot.execute(
        result.trajectory,
        controllers=[],
    )

    if success:
        print(f"Execution completed: {description}.")
        return True

    print(f"Execution failed: {description}.")
    return False


# =========================================================
# PLAN AND OPTIONALLY EXECUTE A NAMED CONFIGURATION
# =========================================================

def plan_and_execute_named(
    robot,
    arm,
    configuration_name,
    description,
):
    """
    Plan to a named SRDF joint configuration, such as 'home'.
    """

    set_start_to_scene_state(robot, arm)

    arm.set_goal_state(
        configuration_name=configuration_name,
    )

    print(f"\nPlanning: {description}")

    result = arm.plan()

    if not result:
        print(f"PLANNING FAILED: {description}")
        return False

    print(f"\nSuccessfully planned: {description}")

    try:
        confirmation = input(
            f"\nExecute '{description}'? Type 'y' to proceed: "
        ).strip().lower()

    except (KeyboardInterrupt, EOFError):
        print("\nExecution cancelled.")
        return False

    if confirmation != "y":
        print("Execution cancelled.")
        return False

    print("\nExecuting trajectory...")

    success = robot.execute(
        result.trajectory,
        controllers=[],
    )

    if success:
        print(f"Execution completed: {description}.")
        return True

    print(f"Execution failed: {description}.")
    return False


# =========================================================
# MAIN PICK-AND-PLACE SEQUENCE
# =========================================================

def main():

    rclpy.init()

    reader = rclpy.create_node(
        "moveit_py_description_reader"
    )

    lidar_node = LidarMoveIt()

    robot = None

    box_attached = False

    try:

        # -------------------------------------------------
        # 1. INITIALISE MOVEITPY
        # -------------------------------------------------

        robot, description_subscriptions = load_moveit(reader)
        _MOVEIT_KEEPALIVE.append(robot)

        lidar_node.get_logger().info(
            "MoveItPy initialised. Waiting for controller discovery..."
        )

        time.sleep(3.0)

        arm = robot.get_planning_component(
            "ur_manipulator"
        )

        # -------------------------------------------------
        # 2. WAIT FOR LIDAR DETECTION
        # -------------------------------------------------

        print("\nWaiting for a detected box pose...")

        deadline = time.monotonic() + 30.0

        while (
            lidar_node.latest_pose is None
            and time.monotonic() < deadline
            and rclpy.ok()
        ):
            rclpy.spin_once(
                lidar_node,
                timeout_sec=0.2,
            )

        if lidar_node.latest_pose is None:
            raise RuntimeError(
                "No detected box pose received within 30 seconds."
            )

        detected = lidar_node.latest_pose

        if detected.header.frame_id != "world":
            raise RuntimeError(
                "Expected the detected pose in the 'world' frame, "
                f"but received {detected.header.frame_id!r}."
            )

        box_x = detected.pose.position.x
        box_y = detected.pose.position.y
        box_top_z = detected.pose.position.z

        print("\nDetected box top centre:")
        print(f"  x = {box_x:.3f} m")
        print(f"  y = {box_y:.3f} m")
        print(f"  z = {box_top_z:.3f} m")

        # -------------------------------------------------
        # 3. CALCULATE THE DESTINATION
        # -------------------------------------------------

        if MIRROR_DESTINATION_X:
            place_x = -box_x
            place_y = box_y
        else:
            place_x = PLACE_X
            place_y = PLACE_Y

        print("\nPredefined placement location:")
        print(f"  x = {place_x:.3f} m")
        print(f"  y = {place_y:.3f} m")

        # Tell MoveIt where the box and the LiDAR are, so it plans
        # around them.
        add_world_objects(robot, lidar_node, box_x, box_y, box_top_z)

        # -------------------------------------------------
        # 4. MOVE TO PRE-GRASP
        # -------------------------------------------------

        pregrasp_target = PoseStamped()

        pregrasp_target.header.frame_id = "world"
        pregrasp_target.header.stamp = detected.header.stamp

        pregrasp_target.pose.position.x = box_x
        pregrasp_target.pose.position.y = box_y
        pregrasp_target.pose.position.z = (
            box_top_z + PREGRASP_CLEARANCE
        )

        # Flange points down at the box. (The detector's orientation
        # describes the box, not how the tool should approach it.)
        pregrasp_target.pose.orientation = TOOL_DOWN

        print("\n--- PRE-GRASP DIAGNOSTICS ---")
        print("Target frame:", pregrasp_target.header.frame_id)
        print(
            "Target position:",
            pregrasp_target.pose.position.x,
            pregrasp_target.pose.position.y,
            pregrasp_target.pose.position.z,
        )
        print(
            "Target quaternion:",
            pregrasp_target.pose.orientation.x,
            pregrasp_target.pose.orientation.y,
            pregrasp_target.pose.orientation.z,
            pregrasp_target.pose.orientation.w,
        )
        print("Current robot state will be read by MoveItPy.")
        print("--- END DIAGNOSTICS ---\n")

        pregrasp_success = plan_and_execute(
            robot,
            arm,
            pregrasp_target,
            "pre-grasp approach",
        )

        if not pregrasp_success:
            print("\nStopping: pre-grasp was not completed.")
            return

        # -------------------------------------------------
        # 5. MOVE TO GRASP APPROACH
        # -------------------------------------------------

        grasp_target = PoseStamped()

        grasp_target.header.frame_id = "world"
        grasp_target.header.stamp = detected.header.stamp

        grasp_target.pose.position.x = box_x
        grasp_target.pose.position.y = box_y
        grasp_target.pose.position.z = (
            box_top_z + GRASP_CLEARANCE
        )

        grasp_target.pose.orientation = pregrasp_target.pose.orientation

        grasp_success = plan_and_execute(
            robot,
            arm,
            grasp_target,
            "grasp approach",
        )

        if not grasp_success:
            print("\nStopping: grasp approach was not completed.")
            return

        # -------------------------------------------------
        # 6. ATTACH THE BOX IN GAZEBO
        # -------------------------------------------------

        if not attach_box(lidar_node):
            print(
                "\nStopping: Gazebo could not attach the box. "
                "The transport motion will not be attempted."
            )
            return

        box_attached = True

        # Mirror the Gazebo weld in MoveIt, so the transport motion is
        # planned with the box hanging under the tool.
        set_box_attached_in_moveit(robot, lidar_node, attach=True)

        # -------------------------------------------------
        # 7. MOVE THE BOX TO THE DESTINATION
        # -------------------------------------------------

        # Moving straight from the grasp pose to the place pose keeps
        # the tool at grasp height the whole way, so the welded box
        # slides along Gazebo's floor. Floor friction then holds the
        # arm back until a joint lags its plan by more than the
        # controller's path tolerance (0.2 rad) and the controller
        # aborts (PATH_TOLERANCE_VIOLATED). A real pick-and-place
        # lifts the object first, carries it clear of everything,
        # and lowers it at the destination.

        # 7a. Lift straight up above the pick location.
        lift_target = make_tool_target(
            box_x, box_y, box_top_z + CARRY_CLEARANCE
        )

        if not plan_and_execute(
            robot, arm, lift_target, "lift box"
        ):
            print("\nLift did not complete. The box remains attached.")
            return

        # 7b. Carry the box over to the destination at the same height.
        carry_target = make_tool_target(
            place_x, place_y, box_top_z + CARRY_CLEARANCE
        )

        if not plan_and_execute(
            robot, arm, carry_target, "carry box to above placement location"
        ):
            print("\nCarry did not complete. The box remains attached.")
            return

        # 7c. Lower the box until it is just above the floor.
        place_target = make_tool_target(
            place_x, place_y,
            grasp_target.pose.position.z + PLACE_DROP_HEIGHT,
        )

        if not plan_and_execute(
            robot, arm, place_target, "lower box onto the floor"
        ):
            print(
                "\nPlacement motion did not complete. "
                "The box remains attached in Gazebo."
            )
            return

        # -------------------------------------------------
        # 8. DETACH THE BOX
        # -------------------------------------------------

        if not detach_box(lidar_node):
            print(
                "\nWARNING: Detachment failed. "
                "The box may still be attached to the robot."
            )
            return

        box_attached = False

        # The box stays where it was placed; MoveIt should avoid it
        # on the way home.
        set_box_attached_in_moveit(robot, lidar_node, attach=False)

        # 8b. Retreat straight up, so the flange (1 cm above the box)
        # moves clear of the box before the bigger move home.
        retreat_target = make_tool_target(
            place_x, place_y, box_top_z + PREGRASP_CLEARANCE
        )

        if not plan_and_execute(
            robot, arm, retreat_target, "retreat above placed box"
        ):
            print("\nRetreat did not complete; not moving home.")
            return

        # -------------------------------------------------
        # 9. RETURN THE ARM HOME
        # -------------------------------------------------

        home_success = plan_and_execute_named(
            robot,
            arm,
            HOME_CONFIGURATION,
            "return robot to home",
        )

        if home_success:
            print("\nPick-and-place sequence completed.")
        else:
            print(
                "\nThe box was placed, but the return-home "
                "motion did not complete."
            )

        # -------------------------------------------------
        # 10. KEEP NODE ALIVE
        # -------------------------------------------------

        print("\nPress Ctrl+C to exit.")

        while rclpy.ok():
            rclpy.spin_once(
                lidar_node,
                timeout_sec=0.5,
            )

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    except Exception as exc:
        print(f"\nERROR: {exc}")
        raise

    finally:

        if box_attached:
            print(
                "\nWARNING: The script is exiting while the box "
                "may still be attached in Gazebo. If the simulation "
                "is still running, detach it manually or restart "
                "the simulation before the next run."
            )

        lidar_node.destroy_node()
        reader.destroy_node()

        # Deliberately NOT calling robot.shutdown() or deleting `robot`:
        # MoveIt 2.12 (Jazzy) segfaults while destroying MoveItPy
        # (inside TrajectoryExecutionManager's node teardown). The process
        # exits with os._exit() instead; see the bottom of this file.

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    exit_code = 0

    try:
        main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        # Workaround for a MoveIt bug: destroying the MoveItPy object
        # crashes (segfault) in MoveIt's own C++ destructors. Everything
        # we need is already cleaned up by now, so leave immediately
        # without running those destructors. The OS releases the memory
        # and network resources. Flush first, because os._exit() skips
        # Python's normal shutdown, including flushing printed output.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
