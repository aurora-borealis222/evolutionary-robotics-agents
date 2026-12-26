"""Per-task configuration: stage names, ground-truth stage checks (evaluator only), LLM task text."""
import numpy as np

def _xy(o): return o.pose.p[0].cpu().numpy()[:2]

def _perceive_ok(ctx, pairs):
    return all(np.linalg.norm(ctx[k][:2] - _xy(o)) < 0.008 for k, o in pairs)

def cube_check(stage, env, ctx):
    u = env.unwrapped
    if stage == "perceive": return _perceive_ok(ctx, (("red_xyz", u.cubeA), ("green_xyz", u.cubeB)))
    if stage == "grasp": return bool(u.evaluate()["is_cubeA_grasped"][0])
    return bool(u.evaluate()["success"][0])

def pyramid_check(stage, env, ctx):
    u = env.unwrapped
    if stage == "perceive":
        return _perceive_ok(ctx, (("red_xyz", u.cubeA), ("green_xyz", u.cubeB), ("blue_xyz", u.cubeC)))
    if stage == "place_a":
        near = np.linalg.norm(_xy(u.cubeA) - _xy(u.cubeB)) <= 0.0616
        return bool(near and u.cubeA.is_static(lin_thresh=1e-2, ang_thresh=0.5)[0])
    if stage == "grasp_c": return bool(u.agent.is_grasping(u.cubeC)[0])
    return bool(u.evaluate()["success"][0])

def tool_check(stage, env, ctx):
    u = env.unwrapped
    tool, cube = u.l_shape_tool, u.cube
    tp, cp = tool.pose.p[0].cpu().numpy(), cube.pose.p[0].cpu().numpy()
    if stage == "perceive":
        return bool(np.linalg.norm(np.asarray(ctx["tool_xyz"])[:2] - tp[:2]) < 0.012
                    and np.linalg.norm(np.asarray(ctx["cube_xyz"])[:2] - cp[:2]) < 0.008)
    held = bool(u.agent.is_grasping(tool)[0])
    if stage == "grasp_tool":
        return held
    if stage == "hook":     # hook block is beyond the cube (in +x) and covers it sideways, tool still held
        M = tool.pose.to_transformation_matrix()[0].cpu().numpy()
        hook = (M @ np.array([0.175, 0.05, 0.0, 1.0]))[:3]
        return bool(held and 0.03 < hook[0] - cp[0] < 0.16 and abs(hook[1] - cp[1]) < 0.03)
    return bool(u.evaluate()["success"][0])

def tool_rot_check(stage, env, ctx):
    if stage == "perceive":
        u = env.unwrapped
        M = u.l_shape_tool.pose.to_transformation_matrix()[0].cpu().numpy()
        yaw = float(np.arctan2(M[1, 0], M[0, 0]))
        d = (float(ctx["tool_yaw"]) - yaw + np.pi) % (2 * np.pi) - np.pi
        return bool(tool_check("perceive", env, ctx) and abs(d) < 0.15)
    return tool_check(stage, env, ctx)

TASKS = {
 "StackCube-v1": dict(
    stages=["perceive", "grasp", "place"], check=cube_check,
    seed="seed_program.py", weak="weak_program.py",
    contract="Contract between stages (the evaluator reads these keys): perceive must store the xyz position of the red cube "
             "in ctx['red_xyz'] and of the green cube in ctx['green_xyz'], as numpy arrays of 3 floats. Other keys are up to you.",
    text="Put the red cube on the green cube (cube side 0.04 m). Colors: 'red', 'green'."),
 "StackPyramid-v1": dict(
    stages=["perceive", "place_a", "grasp_c", "place_c"], check=pyramid_check,
    seed="seed_pyramid.py", weak="weak_pyramid.py",
    contract="Contract between stages (the evaluator reads these keys): perceive must store the xyz position of the red cube "
             "in ctx['red_xyz'], of the green cube in ctx['green_xyz'] and of the blue cube in ctx['blue_xyz'], as numpy arrays of 3 floats. "
             "Other keys are up to you.",
    text="Pyramid: put the red cube next to the green cube on the table (centres 0.054 m apart), "
         "then put the blue cube on top of both (centre height 0.06 m, above the midpoint). "
         "Colors: 'red', 'green', 'blue'. Cube side 0.04 m."),
 "PullCubeTool-v1": dict(
    stages=["perceive", "grasp_tool", "hook", "pull"], check=tool_check,
    seed="seed_tool.py", weak="weak_tool.py",
    contract="Contract between stages (the evaluator reads these keys): perceive must store ctx['tool_xyz'] = the position of "
             "the tool's origin point (see the tool description; numpy array of 3 floats) and ctx['cube_xyz'] = the xyz of the "
             "blue cube. Other keys are up to you.",
    text="Bring the blue cube (side 0.04 m) closer to the robot: the task succeeds when the cube is less than 0.6 m from the "
         "robot base (base at x=-0.615, y=0). The cube starts out of the arm's reach, so use the red L-shaped tool. "
         "Tool (known CAD): its orientation on the table is always the same. It has a straight handle, 0.2 m long and "
         "0.05 m wide and high, running from the tool origin along +x (the origin is the middle of the handle's end face at "
         "table height z=0.025). At the far end (x from 0.15 to 0.2) a hook block, 0.05 m long in x and 0.1 m wide, sticks out "
         "sideways to the +y side (y from 0 to 0.1 in tool coordinates). The robot base is at smaller x than the objects. "
         "Colors: 'red' (tool), 'blue' (cube). Use robot.color_points('red') to get the 3D points of the tool."),
 "PullCubeToolRot-v1": dict(
    stages=["perceive", "grasp_tool", "hook", "pull"], check=tool_rot_check,
    seed="seed_tool_rot.py", weak="weak_tool_rot.py",
    contract="Contract between stages (the evaluator reads these keys): perceive must store ctx['tool_xyz'] = the position of "
             "the tool's origin point (numpy array of 3 floats), ctx['tool_yaw'] = the tool's rotation about the vertical "
             "axis in radians (angle of the direction origin -> hook end, measured from +x, counter-clockwise), and "
             "ctx['cube_xyz'] = the xyz of the blue cube. Other keys are up to you.",
    text="Bring the blue cube (side 0.04 m) closer to the robot: the task succeeds when the cube is less than 0.6 m from the "
         "robot base (base at x=-0.615, y=0). The cube starts out of the arm's reach, so use the red L-shaped tool. "
         "Tool (known CAD): it lies on the table rotated by a random angle within +-60 degrees about the vertical axis. "
         "In tool coordinates it has a straight handle, 0.2 m long and 0.05 m wide and high, running from the tool origin along "
         "the tool's +x axis (the origin is the middle of the handle's end face at table height z=0.025). At the far end "
         "(tool x from 0.15 to 0.2) a hook block, 0.05 m long and 0.1 m wide, sticks out sideways to the tool's +y side "
         "(tool y from 0 to 0.1). The robot base is at smaller world x than the objects. "
         "Colors: 'red' (tool), 'blue' (cube). Use robot.color_points('red') to get the 3D points of the tool."),
}
