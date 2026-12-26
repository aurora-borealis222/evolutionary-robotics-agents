def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        return False
    cube_xyz, cube_yaw = cube_res
    ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)

    pts = robot.color_points('red')
    if pts is None or len(pts) == 0:
        return False
    pts = np.asarray(pts, dtype=float)
    valid = np.all(np.isfinite(pts), axis=1) & (pts[:, 2] > 0.005) & (pts[:, 2] < 0.10)
    pts = pts[valid]
    if len(pts) == 0:
        return False

    med = np.median(pts[:, :2], axis=0)
    dist = np.linalg.norm(pts[:, :2] - med, axis=1)
    pts = pts[dist < 0.35]
    if len(pts) == 0:
        return False

    z_max = float(np.max(pts[:, 2]))
    top = pts[pts[:, 2] > z_max - 0.02]
    if len(top) < 10:
        top = pts

    x_min, x_max = np.percentile(top[:, 0], [0.2, 99.8])
    y_min, y_max = np.percentile(top[:, 1], [0.2, 99.8])

    tool_x = 0.5 * (float(x_min) + (float(x_max) - 0.2))
    if (y_max - y_min) > 0.09:
        tool_y = 0.5 * ((float(y_min) + 0.025) + (float(y_max) - 0.1))
    else:
        tool_y = float(y_min) + 0.025
    tool_z = 0.025

    ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    return True


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    grasp_offset_x = 0.035
    grasp_x = float(tool_xyz[0]) + grasp_offset_x
    grasp_y = float(tool_xyz[1])
    grasp_yaw = 0.0

    ctx['grasp_offset_x'] = grasp_offset_x
    ctx['grasp_x'] = grasp_x
    ctx['grasp_y'] = grasp_y
    ctx['grasp_yaw'] = grasp_yaw

    robot.open()

    approached = False
    for approach_z in (0.15, 0.12, 0.10):
        if robot.move([grasp_x, grasp_y, approach_z], grasp_yaw):
            approached = True
            break
    if not approached:
        return False

    grasped = False
    for grasp_z in (0.025, 0.028, 0.032):
        if robot.move([grasp_x, grasp_y, grasp_z], grasp_yaw):
            grasped = True
            break
    if not grasped:
        return False

    robot.close()

    lifted = False
    for lift_z in (0.12, 0.10, 0.08):
        if robot.move([grasp_x, grasp_y, lift_z], grasp_yaw):
            ctx['lift_z'] = lift_z
            lifted = True
            break
    return lifted


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    grasp_offset_x = ctx['grasp_offset_x']
    grasp_yaw = ctx['grasp_yaw']
    grasp_x = ctx['grasp_x']

    hook_gy = float(cube_xyz[1]) - 0.0625
    cube_back_x = float(cube_xyz[0]) + 0.02

    for clearance in (0.025, 0.02, 0.015, 0.01, 0.035):
        cand_gx = cube_back_x + clearance - 0.15 + grasp_offset_x
        for approach_z in (0.12, 0.10, 0.08):
            moved = robot.move([cand_gx, hook_gy, approach_z], grasp_yaw)
            if not moved:
                if robot.move([grasp_x, hook_gy, approach_z], grasp_yaw):
                    moved = robot.move([cand_gx, hook_gy, approach_z], grasp_yaw)
            if not moved:
                continue

            for pull_z in (0.030, 0.028, 0.032, 0.025):
                if robot.move([cand_gx, hook_gy, pull_z], grasp_yaw):
                    ctx['hook_gx'] = cand_gx
                    ctx['hook_gy'] = hook_gy
                    ctx['pull_z'] = pull_z
                    return True
            break

    return False


def pull(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    grasp_offset_x = ctx['grasp_offset_x']
    grasp_yaw = ctx['grasp_yaw']
    hook_gx = ctx['hook_gx']
    hook_gy = ctx['hook_gy']
    pull_z = ctx['pull_z']

    cube_y = float(cube_xyz[1])
    desired_dist = 0.42
    if abs(cube_y) < desired_dist:
        dx = math.sqrt(desired_dist * desired_dist - cube_y * cube_y)
        target_cube_x = min(-0.20, -0.615 + dx)
    else:
        target_cube_x = -0.35

    target_gx = target_cube_x - 0.15 + grasp_offset_x + 0.02
    target_gx = max(target_gx, -0.40)

    last_gx = hook_gx
    if target_gx < hook_gx:
        total = hook_gx - target_gx
        step = 0.04
        num_steps = max(1, int(math.ceil(total / step)))
        for idx in range(1, num_steps + 1):
            curr_gx = hook_gx - (total * idx / num_steps)
            if not robot.move([curr_gx, hook_gy, pull_z], grasp_yaw):
                if idx == 1:
                    return False
                break
            last_gx = curr_gx

    robot.move([last_gx, hook_gy, pull_z + 0.09], grasp_yaw)
    return True