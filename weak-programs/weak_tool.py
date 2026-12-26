def perceive(robot, ctx):
    robot.move(np.array([-0.30, 0.35, 0.35]), 0.0)          # arm out of the camera view
    pts = robot.color_points("red")
    top = pts[pts[:, 2] > 0.04]                              # top face of the tool
    x0 = top[:, 0].min()                                     # end of the handle nearest to the robot
    handle = top[top[:, 0] < x0 + 0.10]
    ctx["tool_xyz"] = np.array([x0, float(np.median(handle[:, 1])), 0.025])
    ctx["cube_xyz"] = robot.find_color("blue")[0]

def grasp_tool(robot, ctx):
    g = ctx["tool_xyz"] + np.array([0.03, 0.0, 0.0])         # grasp the handle near its end
    robot.open()
    robot.move(g + np.array([0.0, 0.0, 0.10]), 0.0)
    robot.move(g, 0.0)
    robot.close()
    robot.move(g + np.array([0.0, 0.0, 0.30]), 0.0)

def hook(robot, ctx):
    c = ctx["cube_xyz"]
    above = c + np.array([-0.15, 0.0, 0.30])                  # behind the cube, high
    target = c + np.array([-0.07, -0.067, 0.0])               # hook ends up beyond the cube, covering it
    target[2] = 0.025
    robot.move(above, 0.0)
    robot.move(target, 0.0)

def pull(robot, ctx):
    c = ctx["cube_xyz"]
    end = c + np.array([-0.07 - 0.08, -0.067, 0.0])
    end[2] = 0.025
    robot.move(end, 0.0)
