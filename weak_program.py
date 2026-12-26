def perceive(robot, ctx):
    robot.move(np.array([-0.30, 0.35, 0.35]), 0.0)  # move the arm out of the camera view
    ctx["red_xyz"], ctx["yaw_a"] = robot.find_color("red")
    ctx["green_xyz"], _ = robot.find_color("green")

def grasp(robot, ctx):
    a, yaw = ctx["red_xyz"], ctx["yaw_a"]
    robot.open()
    robot.move(a + [0, 0, 0.08], yaw)
    robot.move(a, yaw)
    robot.close()
    robot.move(a + [0, 0, 0.12], yaw)

def place(robot, ctx):
    goal = ctx["green_xyz"] + [0.035, 0, 0.042]
    robot.move(goal + [0, 0, 0.08], ctx["yaw_a"])
    robot.move(goal, ctx["yaw_a"])
    robot.open()
    robot.move(goal + [0, 0, 0.08], ctx["yaw_a"])
