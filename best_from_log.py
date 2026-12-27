def estimate_tool_origin(pts):
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 3:
        return None
    z_top = float(np.percentile(pts[:, 2], 85))
    z_spread = float(np.percentile(pts[:, 2], 95) - np.percentile(pts[:, 2], 70))
    tol = max(0.005, min(0.012, z_spread * 2.5 + 0.003))
    top = pts[pts[:, 2] >= z_top - tol]
    if len(top) < 20:
        top = pts

    x_lo = float(np.percentile(top[:, 0], 1))
    x_hi = float(np.percentile(top[:, 0], 99))

    handle = top[top[:, 0] < x_lo + 0.12]
    if len(handle) >= 10:
        ty = 0.5 * (float(np.percentile(handle[:, 1], 2)) + float(np.percentile(handle[:, 1], 98)))
    else:
        ty = float(np.percentile(top[:, 1], 1)) + 0.025

    hook_only = top[top[:, 1] > ty + 0.04]
    if len(hook_only) >= 10:
        tx = 0.5 * (float(np.percentile(hook_only[:, 0], 2)) + float(np.percentile(hook_only[:, 0], 98))) - 0.175
    else:
        tx = 0.5 * (x_lo + (x_hi - 0.20))

    handle = top[top[:, 0] < tx + 0.13]
    if len(handle) >= 10:
        ty = 0.5 * (float(np.percentile(handle[:, 1], 2)) + float(np.percentile(handle[:, 1], 98)))

    hook_only = top[top[:, 1] > ty + 0.04]
    if len(hook_only) >= 10:
        tx = 0.5 * (float(np.percentile(hook_only[:, 0], 2)) + float(np.percentile(hook_only[:, 0], 98))) - 0.175

    if 0.17 <= (x_hi - x_lo) <= 0.23:
        tx_bbox = 0.5 * (x_lo + (x_hi - 0.20))
        if abs(tx - tx_bbox) > 0.02:
            tx = tx_bbox

    return np.array([tx, ty, 0.025], dtype=float)


def move_first_ok(robot, poses, yaw):
    for pos in poses:
        if robot.move([float(pos[0]), float(pos[1]), float(pos[2])], float(yaw)):
            return pos
    return None


def pull_along_x(robot, start_x, y, z, target_x, yaw, step=0.04):
    cur_x = float(start_x)
    while cur_x > target_x + 1e-4:
        next_x = max(target_x, cur_x - step)
        if not robot.move([next_x, float(y), float(z)], float(yaw)):
            break
        cur_x = next_x
    return cur_x


def perceive(robot, ctx):
    pts = robot.color_points('red')
    tool_xyz = estimate_tool_origin(pts) if pts is not None else None
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is None:
            raise RuntimeError('Red tool not found')
        r_xyz = np.asarray(red_res[0], dtype=float)
        tool_xyz = np.array([r_xyz[0], r_xyz[1], 0.025], dtype=float)

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(cube_res[0], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = cube_xyz
    ctx['tool_yaw'] = 0.0


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    tx, ty = float(tool_xyz[0]), float(tool_xyz[1])
    yaw = float(ctx.get('tool_yaw', 0.0))

    robot.open()
    for offset_x in [0.025, 0.035, 0.045, 0.06]:
        gx = tx + offset_x
        gy = ty
        app = move_first_ok(robot, [[gx, gy, 0.15], [gx, gy, 0.12], [gx, gy, 0.10]], yaw)
        if app is None:
            continue
        grasp = move_first_ok(robot, [[gx, gy, 0.025], [gx, gy, 0.030], [gx, gy, 0.035]], yaw)
        if grasp is None:
            continue
        robot.close()
        ctx['grasp_offset_x'] = offset_x
        ctx['grasp_z'] = float(grasp[2])
        move_first_ok(robot, [[gx, gy, 0.12], [gx, gy, 0.10], [gx, gy, 0.09]], yaw)
        return

    raise RuntimeError('Failed to grasp tool handle')


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    grasp_offset_x = float(ctx.get('grasp_offset_x', 0.025))
    grasp_z = float(ctx.get('grasp_z', 0.025))
    yaw = float(ctx.get('tool_yaw', 0.0))

    hook_inner_dx = 0.15 - grasp_offset_x
    hy = cy - 0.0625
    lift_zs = [grasp_z + 0.095, grasp_z + 0.075, grasp_z + 0.060]
    hook_zs = [grasp_z + 0.003, grasp_z + 0.008, grasp_z]

    for gap in [0.025, 0.015, 0.010]:
        hx = cx + 0.02 + gap - hook_inner_dx
        above = move_first_ok(robot, [[hx, hy, lz] for lz in lift_zs], yaw)
        if above is None:
            continue
        low = move_first_ok(robot, [[hx, hy, hz] for hz in hook_zs], yaw)
        if low is None:
            continue
        ctx['hook_tcp'] = np.array([hx, hy, float(low[2])], dtype=float)
        ctx['hook_inner_dx'] = hook_inner_dx
        return

    raise RuntimeError('Failed to move hook behind cube')


def pull(robot, ctx):
    base_x, base_y = -0.615, 0.0
    yaw = float(ctx.get('tool_yaw', 0.0))

    for attempt in range(2):
        hook_tcp = np.asarray(ctx['hook_tcp'], dtype=float)
        hx, hy, hz = float(hook_tcp[0]), float(hook_tcp[1]), float(hook_tcp[2])
        hook_inner_dx = float(ctx.get('hook_inner_dx', 0.15 - float(ctx.get('grasp_offset_x', 0.025))))
        cy = float(ctx['cube_xyz'][1])

        target_dist = 0.48
        if abs(cy - base_y) < target_dist:
            target_cube_x = base_x + math.sqrt(target_dist * target_dist - (cy - base_y) * (cy - base_y))
        else:
            target_cube_x = base_x + 0.05
        target_tcp_x = target_cube_x + 0.02 - hook_inner_dx

        cur_x = pull_along_x(robot, hx, hy, hz, target_tcp_x, yaw, step=0.04)

        if cy > 0.35:
            cur_y = hy
            target_y = 0.15 - 0.0625
            while cur_y > target_y + 1e-4:
                next_y = max(target_y, cur_y - 0.03)
                if not robot.move([cur_x, next_y, hz], yaw):
                    break
                cur_y = next_y
            hy = cur_y

        move_first_ok(robot, [[cur_x, hy, hz + 0.10], [cur_x, hy, hz + 0.07]], yaw)

        cube_res = robot.find_color('blue')
        if cube_res is None:
            break
        new_cube_xyz = np.asarray(cube_res[0], dtype=float)
        ctx['cube_xyz'] = new_cube_xyz
        dist = math.hypot(float(new_cube_xyz[0]) - base_x, float(new_cube_xyz[1]) - base_y)
        if dist < 0.58:
            break
        if attempt == 0:
            hook(robot, ctx)