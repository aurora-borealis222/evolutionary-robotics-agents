def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is None or len(pts) == 0:
        raise RuntimeError('No red tool points found')
    pts = np.asarray(pts, dtype=float)
    finite_mask = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite_mask]
    if len(pts) == 0:
        raise RuntimeError('No finite red tool points found')

    above_table = pts[pts[:, 2] > 0.005]
    if len(above_table) >= 10:
        pts = above_table

    med_xy = np.median(pts[:, :2], axis=0)
    dists = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    near = pts[dists < 0.25]
    if len(near) >= 10:
        pts = near

    z_hi = np.percentile(pts[:, 2], 95)
    top = pts[pts[:, 2] >= z_hi - 0.015]
    if len(top) < 10:
        top = pts

    x0, x1 = np.percentile(top[:, 0], [0.5, 99.5])
    y0, y1 = np.percentile(top[:, 1], [0.5, 99.5])

    tx_box = 0.5 * (x0 + (x1 - 0.20))
    ty_box = 0.5 * ((y0 + 0.025) + (y1 - 0.10))

    ty = ty_box
    handle_pts = top[top[:, 0] < x1 - 0.065]
    if len(handle_pts) >= 5:
        hy0, hy1 = np.percentile(handle_pts[:, 1], [1.0, 99.0])
        ty_handle = 0.5 * (hy0 + hy1)
        if abs(ty_handle - ty_box) < 0.02:
            ty = ty_handle

    tx = tx_box
    hook_pts = top[top[:, 1] > ty + 0.04]
    if len(hook_pts) >= 5:
        hx0, hx1 = np.percentile(hook_pts[:, 0], [1.0, 99.0])
        tx_hook = 0.5 * (hx0 + hx1) - 0.175
        if abs(tx_hook - tx_box) < 0.02:
            tx = 0.5 * (tx_box + tx_hook)

    ctx['tool_xyz'] = np.array([float(tx), float(ty), 0.025], dtype=float)

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    ctx['cube_xyz'] = np.asarray(cube_res[0], dtype=float)


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    yaw = 0.0
    grasp_offset_x = 0.03
    grasp_x = float(tool_xyz[0] + grasp_offset_x)
    grasp_y = float(tool_xyz[1])
    hover_z = 0.14
    grasp_z = 0.025

    robot.open()

    used_hover_z = None
    for hz in [hover_z, 0.12, 0.10]:
        if robot.move([grasp_x, grasp_y, hz], yaw):
            used_hover_z = hz
            break
    if used_hover_z is None:
        raise RuntimeError('Failed to move above tool handle')

    used_grasp_z = None
    for gz in [grasp_z, 0.030, 0.035]:
        if robot.move([grasp_x, grasp_y, gz], yaw):
            used_grasp_z = gz
            break
    if used_grasp_z is None:
        raise RuntimeError('Failed to descend to tool handle')

    robot.close()

    if not robot.move([grasp_x, grasp_y, used_hover_z], yaw):
        raise RuntimeError('Failed to lift tool')

    ctx['yaw'] = yaw
    ctx['grasp_offset_x'] = grasp_offset_x
    ctx['grasp_z'] = used_grasp_z
    ctx['hover_z'] = used_hover_z


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    yaw = float(ctx.get('yaw', 0.0))
    grasp_offset_x = float(ctx.get('grasp_offset_x', 0.03))
    grasp_z = float(ctx.get('grasp_z', 0.025))
    hover_z = float(ctx.get('hover_z', 0.14))

    tcp_y = float(cube_xyz[1] - 0.060)
    pull_z = float(grasp_z + 0.005)

    placed = False
    for clr in [0.035, 0.025, 0.015, 0.010]:
        hook_face_x = float(cube_xyz[0] + 0.02 + clr)
        tcp_x = float(hook_face_x - 0.15 + grasp_offset_x)

        reached_hover = False
        for hz in [hover_z, 0.115, 0.10]:
            if robot.move([tcp_x, tcp_y, hz], yaw):
                reached_hover = True
                break
        if not reached_hover:
            continue

        robot.move([tcp_x, tcp_y, 0.08], yaw)
        for pz in [pull_z, pull_z + 0.005]:
            if robot.move([tcp_x, tcp_y, pz], yaw):
                ctx['hook_tcp_xyz'] = np.array([tcp_x, tcp_y, pz], dtype=float)
                placed = True
                break
        if placed:
            break

    if not placed:
        raise RuntimeError('Failed to place hook behind cube')


def pull(robot, ctx):
    start_tcp = np.asarray(ctx['hook_tcp_xyz'], dtype=float)
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    yaw = float(ctx.get('yaw', 0.0))
    grasp_offset_x = float(ctx.get('grasp_offset_x', 0.03))
    hover_z = float(ctx.get('hover_z', 0.14))

    base_x = -0.615
    base_y = 0.0
    target_dist = 0.45
    cy = float(cube_xyz[1])

    if abs(cy) < target_dist:
        goal_cube_x = base_x + math.sqrt(target_dist * target_dist - cy * cy)
    else:
        goal_cube_x = base_x + 0.25

    end_tcp_x = float(goal_cube_x + 0.02 - 0.15 + grasp_offset_x)
    tcp_y = float(start_tcp[1])
    pull_z = float(start_tcp[2])

    min_tcp_dist = 0.26
    dy = tcp_y - base_y
    if math.hypot(end_tcp_x - base_x, dy) < min_tcp_dist:
        if abs(dy) < min_tcp_dist:
            end_tcp_x = base_x + math.sqrt(min_tcp_dist * min_tcp_dist - dy * dy)
        else:
            end_tcp_x = start_tcp[0]

    start_x = float(start_tcp[0])
    last_x = start_x
    if end_tcp_x < start_x:
        dist = start_x - end_tcp_x
        steps = max(2, int(math.ceil(dist / 0.035)))
        for idx in range(1, steps + 1):
            frac = float(idx) / float(steps)
            next_x = start_x + frac * (end_tcp_x - start_x)
            if not robot.move([next_x, tcp_y, pull_z], yaw):
                break
            last_x = next_x

    if not robot.move([last_x, tcp_y, hover_z], yaw):
        robot.move([last_x, tcp_y, pull_z + 0.08], yaw)