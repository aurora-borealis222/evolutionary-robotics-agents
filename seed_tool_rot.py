def perceive(robot, ctx):
    robot.move(np.array([-0.30, 0.35, 0.35]), 0.0)          # arm out of the camera view
    pts = robot.color_points("red")
    top = pts[pts[:, 2] > 0.04][:, :2]                       # top face of the tool, xy
    # handle axis: direction of the long side of the minimum-area rectangle
    best = None
    for deg in np.arange(-90, 90, 2.0):
        th = np.deg2rad(deg)
        u = np.array([np.cos(th), np.sin(th)])
        n = np.array([-np.sin(th), np.cos(th)])
        a, b = top @ u, top @ n
        la, lb = a.max() - a.min(), b.max() - b.min()
        if la < lb:                                          # the handle (long side) must lie along u
            continue
        area = la * lb
        if best is None or area < best[0]:
            best = (area, th)
    th = best[1]
    u = np.array([np.cos(th), np.sin(th)])
    if u[0] < 0:
        u = -u
    n = np.array([-u[1], u[0]])
    a, b = top @ u, top @ n
    # the end with the wider cross-section is the hook end; origin end is the other one
    lo, hi = a.min(), a.max()
    width_lo = np.ptp(b[a < lo + 0.04]) if np.any(a < lo + 0.04) else 0.0
    width_hi = np.ptp(b[a > hi - 0.04]) if np.any(a > hi - 0.04) else 0.0
    if width_lo > width_hi:                                  # hook is at the low end: flip the axis
        u = -u
        n = -n
        a, b = top @ u, top @ n
    start = a.min()
    handle_b = np.median(b[a < start + 0.10])
    origin_xy = start * u + handle_b * n
    ctx["tool_xyz"] = np.array([origin_xy[0], origin_xy[1], 0.025])
    ctx["tool_yaw"] = float(np.arctan2(u[1], u[0]))
    ctx["cube_xyz"] = robot.find_color("blue")[0]

def grasp_tool(robot, ctx):
    th = ctx["tool_yaw"]
    u = np.array([np.cos(th), np.sin(th), 0.0])
    g = ctx["tool_xyz"] + 0.03 * u                           # grasp the handle near its end
    robot.open()
    robot.move(g + np.array([0.0, 0.0, 0.10]), th)           # fingers close across the handle
    robot.move(g, th)
    robot.close()
    robot.move(g + np.array([0.0, 0.0, 0.30]), th)

def hook(robot, ctx):
    c = ctx["cube_xyz"]
    above = c + np.array([-0.15, 0.0, 0.30])
    target = c + np.array([-0.07, -0.067, 0.0])
    target[2] = 0.025
    robot.move(above, 0.0)                                   # rotating the wrist turns the tool to the standard orientation
    robot.move(target, 0.0)

def pull(robot, ctx):
    c = ctx["cube_xyz"]
    end = c + np.array([-0.07 - 0.35, -0.067, 0.0])
    end[2] = 0.025
    robot.move(end, 0.0)
