"""Build the two robot models used here from Unitree's own URDFs.

  assets/generated/r1_a7_d_dex3.urdf   whole robot (planar base, lift, waist, arms, head, Dex3-1), for the simulator
  assets/generated/r1_a7_d_upper.urdf  everything above the pelvis, rooted at pelvis_link, for IK and gravity torques

Unitree publishes the R1-A7-D with Dex1 grippers or Dex2-5 hands, but not with Dex3-1. The Dex3-1 mount below is an
ESTIMATE: on the G1-D both hands bolt to the same flange, so the R1-D Dex1 flange is reused. Measure it on the robot.
"""
import copy
import os
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R1D = os.path.join(ROOT, "assets", "r1_d")
HAND = os.path.join(ROOT, "third_party", "xr_teleoperate", "assets", "unitree_hand")
OUT = os.path.join(ROOT, "assets", "generated")
DEX3_MOUNT_XYZ = "0.0485 0 0.02"
BASE_HEIGHT = 0.155  # base_link above the floor with the wheels on the ground
WRIST_PITCH = 0.5236  # the published URDF has a typo (0.5326) on the right side


def parse(path, mesh_dir):
    root = ET.parse(path).getroot()
    for link in root.findall("link"):
        if "dex1" in link.get("name"):  # removed below, so its meshes are not downloaded
            for shape in link.findall("visual") + link.findall("collision"):
                link.remove(shape)
    for mesh in root.iter("mesh"):
        full = os.path.join(mesh_dir, os.path.basename(mesh.get("filename")))
        assert os.path.exists(full), full
        mesh.set("filename", os.path.relpath(full, OUT))
    return root


def child_map(root):
    out = {}
    for j in root.findall("joint"):
        out.setdefault(j.find("parent").get("link"), []).append(j)
    return out


def subtree(root, link):
    """Names of link and everything below it, and the joints in between."""
    kids, links, joints, todo = child_map(root), [], [], [link]
    while todo:
        name = todo.pop()
        links.append(name)
        for j in kids.get(name, []):
            joints.append(j)
            todo.append(j.find("child").get("link"))
    return links, joints


def add_joint(root, name, kind, parent, child, xyz="0 0 0", axis=None, limit=None):
    j = ET.SubElement(root, "joint", name=name, type=kind)
    ET.SubElement(j, "origin", xyz=xyz, rpy="0 0 0")
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)
    if axis:
        ET.SubElement(j, "axis", xyz=axis)
    if limit:
        ET.SubElement(j, "limit", lower=str(-limit), upper=str(limit), effort="10000", velocity="10")


def small_link(root, name):
    inertial = ET.SubElement(ET.SubElement(root, "link", name=name), "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value="0.01")
    ET.SubElement(inertial, "inertia", ixx="1e-4", iyy="1e-4", izz="1e-4", ixy="0", ixz="0", iyz="0")


def with_dex3():
    robot = parse(os.path.join(R1D, "r1_d_with_dex1_1.urdf"), os.path.join(R1D, "meshes"))
    for side in ("left", "right"):
        links, joints = subtree(robot, f"{side}_dex1_base_link")
        for j in robot.findall("joint"):
            if j in joints or j.find("child").get("link") == f"{side}_dex1_base_link":
                robot.remove(j)
        for l in robot.findall("link"):
            if l.get("name") in links:
                robot.remove(l)
        hand = parse(os.path.join(HAND, f"unitree_dex3_{side}.urdf"), os.path.join(HAND, "meshes"))
        links, joints = subtree(hand, f"{side}_hand_palm_link")
        skip = {"thumb_tip", "index_tip", "middle_tip"}  # massless marker frames, same names on both hands
        for l in hand.findall("link"):
            if l.get("name") in links and l.get("name") not in skip:
                robot.append(copy.deepcopy(l))
        for j in joints:
            if j.find("child").get("link") not in skip:
                robot.append(copy.deepcopy(j))
        add_joint(robot, f"{side}_hand_palm_joint", "fixed", f"{side}_wrist_yaw_link", f"{side}_hand_palm_link",
                  DEX3_MOUNT_XYZ)
    for j in robot.findall("joint"):
        if j.get("name").endswith("wrist_pitch_joint"):
            j.find("limit").set("lower", str(-WRIST_PITCH))
            j.find("limit").set("upper", str(WRIST_PITCH))
        if "Wheel" in j.get("name") or "caster" in j.get("name"):
            j.set("type", "fixed")  # the simulated base is moved directly
    return robot


def write(root, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    print("wrote", os.path.relpath(path, ROOT))


def main():
    robot = with_dex3()

    upper = ET.Element("robot", name="r1_a7_d_upper")
    links, joints = subtree(robot, "pelvis_link")
    for l in robot.findall("link"):
        if l.get("name") in links:
            upper.append(copy.deepcopy(l))
    for j in joints:
        upper.append(copy.deepcopy(j))
    write(upper, "r1_a7_d_upper.urdf")

    ET.SubElement(robot, "link", name="odom")
    small_link(robot, "base_x_link")
    small_link(robot, "base_y_link")
    add_joint(robot, "base_x", "prismatic", "odom", "base_x_link", f"0 0 {BASE_HEIGHT}", "1 0 0", 100)
    add_joint(robot, "base_y", "prismatic", "base_x_link", "base_y_link", axis="0 1 0", limit=100)
    add_joint(robot, "base_yaw", "continuous", "base_y_link", "base_link", axis="0 0 1")
    mj = ET.Element("mujoco")
    ET.SubElement(mj, "compiler", meshdir=".", strippath="false", discardvisual="false", balanceinertia="true")
    robot.insert(0, mj)
    robot.set("name", "r1_a7_d_dex3")
    write(robot, "r1_a7_d_dex3.urdf")


if __name__ == "__main__":
    main()
