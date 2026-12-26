def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is not None:
        pts = np.asarray(pts, dtype=float)
    if pts is not None and pts.ndim == 2 and len(pts) >= 20:
        z_max = float(np.percentile(pts[:, 2], 99.5))
        valid = pts[pts[:, 2] > z_max - 0.035]
        if len(valid) < 10:
            valid = pts
        xs = valid[:, 0]
        ys = valid[:, 1]
        x_min = float(np.percentile(xs, 0.2))
        x_max = float(np.percentile(xs, 99.8))
        y_min = float(np.percentile(ys, 0.2))
        y_max = float(np.percentile(ys, 99.8))
        ox = 0.5 * (x_min + (x_max - 0.20))
        oy_bbox = 0.5 * ((y_min + 0.025) + (y_max - 0.10))
        oy = oy_bbox
        handle_pts = valid[valid[:, 0] < ox + 0.13]
        if len(handle_pts) >= 20:
            hy_min = float(np.percentile(handle_pts[:, 1], 0.5))
            hy_max = float(np.percentile(handle_pts[:, 1], 99.5))
            if abs((hy_max - hy_min) - 0.05) < 0.015:
                oy_handle = 0.5 * (hy_min + hy_max)
                oy = oy_handle
        tool_xyz = np.array([ox, oy, 0.025], dtype=float)
    else:
        fallback = robot.find_color('red')
        if fallback is None:
            raise RuntimeError('Red tool not found')
        tool_xyz = np.asarray(fallback[0], dtype=float)
        tool_xyz[2] = 0.025

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(cube_res[0], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    grasp_dx = 0.03
    grasp_offset = np.array([grasp_dx, 0.0, 0.0], dtype=float)
    grasp_xyz = tool_xyz + grasp_offset
    gx = float(grasp_xyz[0])
    gy = float(grasp_xyz[1])
    gz = float(grasp_xyz[2])

    robot.open()

    ok = False
    for approach_z in (0.14, 0.12, 0.10):
        if robot.move([gx, gy, approach_z], 0.0):
            ok = True
            break
    if not ok:
        raise RuntimeError('Failed to move above tool handle')

    if not robot.move([gx, gy, gz], 0.0):
        raise RuntimeError('Failed to move down to grasp tool handle')

    robot.close()

    lift_z = 0.10
    for z_try in (0.10, 0.09, 0.08):
        if robot.move([gx, gy, z_try], 0.0):
            lift_z = z_try
            break

    ctx['grasp_offset'] = grasp_offset
    ctx['high_z'] = lift_z
    ctx['pull_z'] = 0.030


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    grasp_offset = np.asarray(ctx['grasp_offset'], dtype=float)
    pull_z = float(ctx.get('pull_z', 0.030))

    cx = float(cube_xyz[0])
    cy = float(cube_xyz[1])
    hook_oy = cy - 0.0625

    placed = False
    chosen_hook_ox = None
    chosen_high_z = None

    for clearance in (0.03, 0.025, 0.02, 0.015, 0.01):
        hook_ox = cx + 0.02 + clearance - 0.15
        for hz in (0.10, 0.09, 0.085):
            tcp_high = [hook_ox + float(grasp_offset[0]), hook_oy + float(grasp_offset[1]), hz]
            if robot.move(tcp_high, 0.0):
                chosen_hook_ox = hook_ox
                chosen_high_z = hz
                placed = True
                break
        if placed:
            break

    if not placed:
        raise RuntimeError('Failed to position tool above hook pose')

    lowered = False
    for low_z in (pull_z, 0.025, 0.035):
        tcp_low = [chosen_hook_ox + float(grasp_offset[0]), hook_oy + float(grasp_offset[1]), low_z]
        if robot.move(tcp_low, 0.0):
            pull_z = low_z
            lowered = True
            break

    if not lowered:
        raise RuntimeError('Failed to lower tool behind cube')

    ctx['hook_origin_xy'] = np.array([chosen_hook_ox, hook_oy], dtype=float)
    ctx['high_z'] = chosen_high_z
    ctx['pull_z'] = pull_z


def pull(robot, ctx):
    grasp_offset = np.asarray(ctx['grasp_offset'], dtype=float)
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    hook_origin_xy = np.asarray(ctx['hook_origin_xy'], dtype=float)
    pull_z = float(ctx.get('pull_z', 0.030))

    hook_ox = float(hook_origin_xy[0])
    hook_oy = float(hook_origin_xy[1])
    cy = float(cube_xyz[1])

    base_x = -0.615
    base_y = 0.0
    target_dist = 0.45
    dy = cy - base_y
    if abs(dy) < target_dist:
        final_cube_x = base_x + math.sqrt(target_dist * target_dist - dy * dy)
    else:
        final_cube_x = base_x + 0.25

    final_hook_ox = final_cube_x + 0.02 - 0.15
    min_tcp_x = base_x + 0.26
    final_tcp_x = final_hook_ox + float(grasp_offset[0])
    if final_tcp_x < min_tcp_x:
        final_hook_ox = min_tcp_x - float(grasp_offset[0])

    if final_hook_ox < hook_ox:
        pull_dist = hook_ox - final_hook_ox
        steps = max(6, int(math.ceil(pull_dist / 0.025)))
        for step in range(1, steps + 1):
            frac = float(step) / float(steps)
            cur_ox = hook_ox + frac * (final_hook_ox - hook_ox)
            tcp_xyz = [cur_ox + float(grasp_offset[0]), hook_oy + float(grasp_offset[1]), pull_z]
            robot.move(tcp_xyz, 0.0)

    final_x = min(final_hook_ox, hook_ox) + float(grasp_offset[0])
    final_y = hook_oy + float(grasp_offset[1])
    for lift_z in (0.12, 0.10):
        if robot.move([final_x, final_y, lift_z], 0.0):
            break