def perceive(robot, ctx):
    robot.move(np.array([-0.30, 0.35, 0.35]), 0.0)   # убрать руку из кадра камеры
    for color in ("red", "green", "blue"):
        ctx[color + "_xyz"], ctx["yaw_" + color] = robot.find_color(color)

def perpendicular_yaw(direction, near):
    """Wrist yaw so that the fingers' closing axis is perpendicular to `direction`."""
    psi = math.atan2(direction[1], direction[0])
    return min((psi + k * math.pi for k in (-2, -1, 0, 1, 2)), key=lambda x: abs(x - near))

def pick(robot, p, yaw):
    robot.open()
    robot.move(p + [0, 0, 0.08], yaw)
    robot.move(p, yaw)
    robot.close()
    robot.move(p + [0, 0, 0.12], yaw)

def put(robot, p, yaw):
    robot.move(p + [0, 0, 0.08], yaw)
    robot.move(p, yaw)
    robot.open()
    robot.move(p + [0, 0, 0.08], yaw)

def place_a(robot, ctx):
    a, b, c = ctx["red_xyz"], ctx["green_xyz"], ctx["blue_xyz"]
    options = [np.array([dx, dy, 0.0]) for dx, dy in ((0.054, 0), (-0.054, 0), (0, 0.054), (0, -0.054))]
    off = max(options, key=lambda o: np.linalg.norm((b + o)[:2] - c[:2]))
    goal = b + off
    pick(robot, a, ctx["yaw_red"])
    put(robot, goal, perpendicular_yaw(off, ctx["yaw_red"]))   # fingers do not touch the neighbour
    ctx["red_xyz"] = goal

def grasp_c(robot, ctx):
    robot.open()
    robot.move(ctx["blue_xyz"] + [0, 0, 0.08], ctx["yaw_blue"])
    robot.move(ctx["blue_xyz"], ctx["yaw_blue"])
    robot.close()
    robot.move(ctx["blue_xyz"] + [0, 0, 0.12], ctx["yaw_blue"])

def place_c(robot, ctx):
    mid = (ctx["red_xyz"] + ctx["green_xyz"]) / 2
    goal = np.array([mid[0] + 0.035, mid[1], 0.06])
    yaw = perpendicular_yaw(ctx["red_xyz"] - ctx["green_xyz"], ctx["yaw_blue"])
    robot.move(goal + [0, 0, 0.08], yaw)
    robot.move(goal, yaw)
    robot.open()
    robot.move(goal + [0, 0, 0.08], yaw)
