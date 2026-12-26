def perceive(robot, ctx):
    pts_raw = robot.color_points('red')
    if pts_raw is None:
        raise RuntimeError('No red tool points found')
    pts = np.asarray(pts_raw, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise RuntimeError('Invalid red tool points')
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]
    if len(pts) == 0:
        raise RuntimeError('No finite red tool points')

    z_top = float(np.percentile(pts[:, 2], 95))
    top = pts[pts[:, 2] >= z_top - 0.012]
    if len(top) < 15:
        top = pts[pts[:, 2] >= z_top - 0.025]
    if len(top) < 10:
        top = pts

    x_lo = float(np.percentile(top[:, 0], 0.5))
    x_hi = float(np.percentile(top[:, 0], 99.5))
    if 0.16 <= (x_hi - x_lo) <= 0.24:
        x0 = 0.5 * (x_lo + (x_hi - 0.20))
    else:
        x0 = x_lo

    handle = top[top[:, 0] < x0 + 0.13]
    if len(handle) >= 8:
        hy_lo = float(np.percentile(handle[:, 1], 1.0))
        hy_hi = float(np.percentile(handle[:, 1], 99.0))
        y0 = 0.5 * (hy_lo + hy_hi)
    else:
        y0 = float(np.percentile(top[:, 1], 1.0)) + 0.025

    hook_pts = top[top[:, 0] >= x0 + 0.145]
    hook_ext = hook_pts[hook_pts[:, 1] > y0 + 0.035]
    if len(hook_ext) >= 5:
        hook_tip_y = float(np.percentile(hook_ext[:, 1], 99.5))
        hook_x_lo = float(np.percentile(hook_ext[:, 0], 1.0))
        hook_x_hi = float(np.percentile(hook_ext[:, 0], 99.0))
        if 0.03 <= (hook_x_hi - hook_x_lo) <= 0.07:
            x0_from_hook = 0.5 * (hook_x_lo + hook_x_hi) - 0.175
            if abs(x0_from_hook - x0) < 0.02:
                x0 = 0.5 * (x0 + x0_from_hook)
        hook_tip_rel = hook_tip_y - y0
    else:
        hook_tip_rel = 0.10

    if not (0.07 <= hook_tip_rel <= 0.13):
        hook_tip_rel = 0.10

    if abs(z_top - 0.05) <= 0.015:
        z0 = 0.025
    else:
        z0 = z_top - 0.025

    tool_xyz = np.array([x0, y0, z0], dtype=float)

    cube_info = robot.find_color('blue')
    if cube_info is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(cube_info[0], dtype=float)
    cube_yaw = float(cube_info[1])

    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = cube_yaw
    ctx['hook_tip_rel'] = hook_tip_rel
    ctx['hook_inner_rel'] = 0.15
    ctx['handle_half_w'] = 0.025


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    grasp_z = float(tool_xyz[2])
    lift_z = grasp_z + 0.12

    robot.open()

    chosen_offset_x = None
    for offset_x in (0.03, 0.04, 0.05, 0.025):
        gx = float(tool_xyz[0] + offset_x)
        gy = float(tool_xyz[1])
        if not robot.move(np.array([gx, gy, lift_z], dtype=float), 0.0):
            continue
        if robot.move(np.array([gx, gy, grasp_z], dtype=float), 0.0):
            chosen_offset_x = offset_x
            break
        robot.move(np.array([gx, gy, lift_z], dtype=float), 0.0)

    if chosen_offset_x is None:
        raise RuntimeError('Failed to reach tool grasp pose')

    robot.close()

    gx = float(tool_xyz[0] + chosen_offset_x)
    gy = float(tool_xyz[1])
    robot.move(np.array([gx, gy, lift_z], dtype=float), 0.0)

    ctx['grasp_offset'] = np.array([chosen_offset_x, 0.0, 0.0], dtype=float)
    ctx['grasp_z'] = grasp_z
    ctx['lift_z'] = lift_z


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    grasp_offset = ctx['grasp_offset']
    hook_inner_rel = float(ctx.get('hook_inner_rel', 0.15))
    hook_tip_rel = float(ctx.get('hook_tip_rel', 0.10))
    handle_half_w = float(ctx.get('handle_half_w', 0.025))
    grasp_z = float(ctx['grasp_z'])
    lift_z = float(ctx['lift_z'])

    dx_hook_inner = hook_inner_rel - float(grasp_offset[0])
    pocket_y_rel = 0.5 * (handle_half_w + hook_tip_rel)
    dy_pocket = pocket_y_rel - float(grasp_offset[1])

    hook_z = grasp_z + 0.005
    hook_y = float(cube_xyz[1] - dy_pocket)
    cube_half = 0.02

    placed = False
    chosen_x = None
    for clearance in (0.035, 0.025, 0.015, 0.010):
        hook_x = float(cube_xyz[0] + cube_half + clearance - dx_hook_inner)
        if not robot.move(np.array([hook_x, hook_y, lift_z], dtype=float), 0.0):
            continue
        if robot.move(np.array([hook_x, hook_y, hook_z], dtype=float), 0.0):
            chosen_x = hook_x
            placed = True
            break
        robot.move(np.array([hook_x, hook_y, lift_z], dtype=float), 0.0)

    if not placed:
        raise RuntimeError('Failed to place hook behind cube')

    ctx['hook_tcp'] = np.array([chosen_x, hook_y, hook_z], dtype=float)
    ctx['dx_hook_inner'] = dx_hook_inner
    ctx['dy_pocket'] = dy_pocket
    ctx['hook_z'] = hook_z


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    cube_half = 0.02
    target_dist = 0.44
    min_base_dist = 0.30
    step = 0.035

    hx, hy, hz = [float(v) for v in ctx['hook_tcp']]
    dx_hook_inner = float(ctx['dx_hook_inner'])
    dy_pocket = float(ctx['dy_pocket'])
    lift_z = float(ctx['lift_z'])
    cube_y = float(ctx['cube_xyz'][1])

    for attempt in range(2):
        dy_base = abs(cube_y - base_y)
        if dy_base < target_dist:
            target_cube_x = base_x + math.sqrt(target_dist * target_dist - dy_base * dy_base)
        else:
            target_cube_x = base_x + 0.25

        target_tcp_x = target_cube_x + cube_half - dx_hook_inner

        hy_base = abs(hy - base_y)
        if hy_base < min_base_dist:
            min_tcp_x = base_x + math.sqrt(min_base_dist * min_base_dist - hy_base * hy_base)
        else:
            min_tcp_x = base_x + 0.20

        if target_tcp_x < min_tcp_x:
            target_tcp_x = min_tcp_x

        cur_x = hx
        while cur_x > target_tcp_x + 1e-4:
            next_x = max(target_tcp_x, cur_x - step)
            if not robot.move(np.array([next_x, hy, hz], dtype=float), 0.0):
                break
            cur_x = next_x

        robot.move(np.array([cur_x, hy, lift_z], dtype=float), 0.0)

        if attempt == 0:
            found = robot.find_color('blue')
            if found is None:
                break
            new_cube = np.asarray(found[0], dtype=float)
            dist = math.hypot(float(new_cube[0]) - base_x, float(new_cube[1]) - base_y)
            ctx['cube_xyz'] = new_cube
            if dist < 0.55:
                break

            cube_y = float(new_cube[1])
            hy = cube_y - dy_pocket
            placed = False
            for clearance in (0.035, 0.025, 0.015, 0.010):
                cand_x = float(new_cube[0] + cube_half + clearance - dx_hook_inner)
                if not robot.move(np.array([cand_x, hy, lift_z], dtype=float), 0.0):
                    continue
                if robot.move(np.array([cand_x, hy, hz], dtype=float), 0.0):
                    hx = cand_x
                    placed = True
                    break
                robot.move(np.array([cand_x, hy, lift_z], dtype=float), 0.0)
            if not placed:
                break