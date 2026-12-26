def perceive(robot, ctx):
    blue = robot.find_color('blue')
    if blue is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(blue[0], dtype=float)[:3]

    raw_pts = robot.color_points('red')
    pts = np.asarray(raw_pts, dtype=float) if raw_pts is not None else np.empty((0, 3))
    if pts.ndim == 2 and pts.shape[1] >= 3:
        pts = pts[:, :3]
        pts = pts[np.all(np.isfinite(pts), axis=1)]
    else:
        pts = np.empty((0, 3))

    if len(pts) >= 5:
        z_top = float(np.percentile(pts[:, 2], 98))
        top = pts[pts[:, 2] >= z_top - 0.01]
        work = top if len(top) >= 20 else pts

        xs = work[:, 0]
        x_min = float(np.percentile(xs, 0.5))
        x_max = float(np.percentile(xs, 99.5))
        x0 = 0.5 * (x_min + x_max) - 0.1

        handle = work[work[:, 0] < x0 + 0.14]
        if len(handle) >= 10:
            hys = handle[:, 1]
            y0 = 0.5 * (float(np.percentile(hys, 1.0)) + float(np.percentile(hys, 99.0)))
        else:
            ys = work[:, 1]
            y0 = 0.5 * (float(np.percentile(ys, 0.5)) + float(np.percentile(ys, 99.5))) - 0.0375

        tool_xyz = np.array([x0, y0, 0.025], dtype=float)
    else:
        red = robot.find_color('red')
        if red is None:
            raise RuntimeError('Red tool not found')
        red_xyz = np.asarray(red[0], dtype=float)[:3]
        tool_xyz = np.array([red_xyz[0] - 0.1, red_xyz[1] - 0.0375, 0.025], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    gx = 0.035
    grasp_x = float(tool_xyz[0] + gx)
    grasp_y = float(tool_xyz[1])
    grasp_z = float(tool_xyz[2])
    yaw = 0.0

    robot.open()

    moved = False
    for dz in [0.12, 0.09, 0.07]:
        if robot.move([grasp_x, grasp_y, grasp_z + dz], yaw):
            moved = True
            break
    if not moved:
        raise RuntimeError('Failed to move above tool handle')

    if not robot.move([grasp_x, grasp_y, grasp_z], yaw):
        raise RuntimeError('Failed to descend to tool handle')

    robot.close()

    z_lift = None
    for dz in [0.08, 0.06, 0.045]:
        cand_z = grasp_z + dz
        if robot.move([grasp_x, grasp_y, cand_z], yaw):
            z_lift = cand_z
            break
    if z_lift is None:
        raise RuntimeError('Failed to lift tool')

    ctx['grasp_offset_x'] = gx
    ctx['grasp_z'] = grasp_z
    ctx['yaw'] = yaw
    ctx['z_lift'] = z_lift


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    gx = float(ctx['grasp_offset_x'])
    grasp_z = float(ctx['grasp_z'])
    yaw = float(ctx['yaw'])
    z_lift = float(ctx['z_lift'])

    dx_hook_inner = 0.15 - gx
    pocket_y_center = 0.5 * (0.025 + 0.10)
    target_y = float(cube_xyz[1] - pocket_y_center)

    z_clear_candidates = [z_lift]
    for z_alt in [grasp_z + 0.07, grasp_z + 0.06, grasp_z + 0.05]:
        if z_alt < z_lift - 0.002:
            z_clear_candidates.append(z_alt)

    clearances = [0.03, 0.025, 0.02, 0.015]
    z_hook_candidates = [grasp_z + 0.005, grasp_z + 0.01, grasp_z + 0.002]

    placed = False
    chosen_x = None
    chosen_z = None

    for clearance in clearances:
        cand_x = float(cube_xyz[0] + 0.02 + clearance - dx_hook_inner)
        over_ok = False
        for z_c in z_clear_candidates:
            if robot.move([cand_x, target_y, z_c], yaw):
                over_ok = True
                break
        if not over_ok:
            continue

        for z_h in z_hook_candidates:
            if robot.move([cand_x, target_y, z_h], yaw):
                chosen_x = cand_x
                chosen_z = z_h
                placed = True
                break
        if placed:
            break

    if not placed:
        raise RuntimeError('Failed to place hook behind cube')

    ctx['hook_tcp'] = np.array([chosen_x, target_y, chosen_z], dtype=float)
    ctx['dx_hook_inner'] = dx_hook_inner


def pull(robot, ctx):
    hook_tcp = np.asarray(ctx['hook_tcp'], dtype=float)
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    dx_hook_inner = float(ctx['dx_hook_inner'])
    yaw = float(ctx['yaw'])
    z_lift = float(ctx['z_lift'])

    base_x = -0.615
    cube_y = float(cube_xyz[1])
    if abs(cube_y) < 0.45:
        needed_dx = math.sqrt(max(0.0, 0.48 * 0.48 - cube_y * cube_y))
        target_cube_x = min(-0.15, base_x + needed_dx)
    else:
        target_cube_x = -0.25

    target_tcp_x = max(target_cube_x + 0.02 - dx_hook_inner, -0.35)

    start_x = float(hook_tcp[0])
    pull_y = float(hook_tcp[1])
    pull_z = float(hook_tcp[2])
    last_x = start_x

    dist = start_x - target_tcp_x
    if dist > 0.0:
        steps = max(1, int(math.ceil(dist / 0.04)))
        for step in range(1, steps + 1):
            cur_x = start_x - dist * (step / steps)
            if robot.move([cur_x, pull_y, pull_z], yaw):
                last_x = cur_x
            else:
                break

    robot.move([last_x, pull_y, z_lift], yaw)