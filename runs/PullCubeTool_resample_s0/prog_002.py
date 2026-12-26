def perceive(robot, ctx):
    pts_raw = robot.color_points('red')
    pts = np.asarray(pts_raw, dtype=float) if pts_raw is not None else np.zeros((0, 3), dtype=float)

    if pts.ndim == 2 and pts.shape[0] >= 10 and pts.shape[1] == 3:
        z_ref = float(np.percentile(pts[:, 2], 90))
        top = pts[pts[:, 2] >= z_ref - 0.015]
        if top.shape[0] < 10:
            top = pts

        z_top = float(np.median(top[:, 2]))
        tz = z_top - 0.025

        x_hi_all = float(np.percentile(top[:, 0], 99.5))
        x_lo_all = float(np.percentile(top[:, 0], 0.5))

        handle_pts = top[top[:, 0] < x_hi_all - 0.065]
        if handle_pts.shape[0] >= 5:
            hy_lo = float(np.percentile(handle_pts[:, 1], 0.5))
            hy_hi = float(np.percentile(handle_pts[:, 1], 99.5))
            ty = 0.5 * (hy_lo + hy_hi)
        else:
            ty = float(np.percentile(top[:, 1], 1)) + 0.025

        band = top[np.abs(top[:, 1] - ty) <= 0.020]
        if band.shape[0] >= 10:
            bx_lo = float(np.percentile(band[:, 0], 0.5))
            bx_hi = float(np.percentile(band[:, 0], 99.5))
            if 0.17 <= (bx_hi - bx_lo) <= 0.23:
                tx = 0.5 * (bx_lo + bx_hi) - 0.10
            else:
                tx = 0.5 * (x_lo_all + x_hi_all) - 0.10
        else:
            tx = 0.5 * (x_lo_all + x_hi_all) - 0.10

        hook_pts = top[top[:, 1] > ty + 0.040]
        if hook_pts.shape[0] >= 5 and not (0.17 <= (x_hi_all - x_lo_all) <= 0.23):
            tx = float(np.median(hook_pts[:, 0])) - 0.175

        tool_xyz = np.array([tx, ty, tz], dtype=float)
    else:
        red_res = robot.find_color('red')
        if red_res is None:
            raise RuntimeError('Red tool not found')
        r_xyz = np.asarray(red_res[0], dtype=float)
        tool_xyz = np.array([r_xyz[0] - 0.10, r_xyz[1], 0.025], dtype=float)

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(cube_res[0], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = float(cube_res[1])


def grasp_tool(robot, ctx):
    tx, ty, tz = [float(v) for v in ctx['tool_xyz']]
    grasp_z = tz
    hover_z = tz + 0.12

    robot.open()
    grasped = False
    chosen_g = 0.030

    for g in (0.030, 0.035, 0.045, 0.060):
        gx = tx + g
        gy = ty
        if not robot.move([gx, gy, hover_z], 0.0):
            continue
        if not robot.move([gx, gy, grasp_z], 0.0):
            robot.move([gx, gy, hover_z], 0.0)
            continue
        robot.close()
        robot.move([gx, gy, hover_z], 0.0)
        chosen_g = g
        grasped = True
        break

    if not grasped:
        raise RuntimeError('Failed to grasp tool handle')

    ctx['grasp_offset_x'] = chosen_g
    ctx['grasp_offset_y'] = 0.0
    ctx['grasp_z'] = grasp_z
    ctx['hover_z'] = hover_z


def hook(robot, ctx):
    cx, cy, cz = [float(v) for v in ctx['cube_xyz']]
    g = float(ctx.get('grasp_offset_x', 0.030))
    grasp_z = float(ctx.get('grasp_z', 0.025))
    work_z = grasp_z + 0.005
    hover_z = float(ctx.get('hover_z', grasp_z + 0.12))

    base_x = -0.615
    base_y = 0.0
    lx_hook = 0.15 - g
    radial_yaw = math.atan2(cy - base_y, cx - base_x)

    candidates = []
    for yaw in (0.0, radial_yaw):
        for ly_h in (0.0625, 0.055, 0.070):
            for d_behind in (0.045, 0.038, 0.032):
                candidates.append((yaw, d_behind, ly_h))

    hooked = False
    for yaw, d_behind, ly_h in candidates:
        c = math.cos(yaw)
        s = math.sin(yaw)
        hx = cx + d_behind * c
        hy = cy + d_behind * s
        px = hx - (lx_hook * c - ly_h * s)
        py = hy - (lx_hook * s + ly_h * c)

        if not robot.move([px, py, hover_z], yaw):
            continue
        if not robot.move([px, py, work_z], yaw):
            robot.move([px, py, hover_z], yaw)
            continue

        ctx['hook_tcp'] = np.array([px, py, work_z], dtype=float)
        ctx['hook_yaw'] = float(yaw)
        ctx['hook_lx'] = float(lx_hook)
        ctx['hook_ly'] = float(ly_h)
        ctx['hook_d_behind'] = float(d_behind)
        ctx['work_z'] = float(work_z)
        hooked = True
        break

    if not hooked:
        raise RuntimeError('Failed to place hook behind cube')


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    target_dist = 0.44

    for attempt in range(2):
        px, py, work_z = [float(v) for v in ctx['hook_tcp']]
        yaw = float(ctx['hook_yaw'])
        d_behind = float(ctx['hook_d_behind'])
        hover_z = float(ctx.get('hover_z', work_z + 0.115))
        cx, cy = float(ctx['cube_xyz'][0]), float(ctx['cube_xyz'][1])

        dx = -math.cos(yaw)
        dy = -math.sin(yaw)
        t_contact = max(0.0, d_behind - 0.020)

        t_total = 0.0
        best_dist = math.hypot(cx - base_x, cy - base_y)
        for k in range(1, 71):
            t = 0.01 * k
            move_cube = max(0.0, t - t_contact)
            ex = cx + move_cube * dx
            ey = cy + move_cube * dy
            dist = math.hypot(ex - base_x, ey - base_y)
            t_total = t
            if dist <= target_dist:
                break
            if dist > best_dist + 1e-4:
                t_total = max(0.0, t - 0.01)
                break
            best_dist = dist

        n_steps = max(1, int(math.ceil(t_total / 0.05)))
        last_x = px
        last_y = py
        for i in range(1, n_steps + 1):
            t = t_total * (i / n_steps)
            nx = px + t * dx
            ny = py + t * dy
            if not robot.move([nx, ny, work_z], yaw):
                break
            last_x = nx
            last_y = ny

        robot.move([last_x, last_y, hover_z], yaw)

        if attempt == 0:
            check = robot.find_color('blue')
            if check is None:
                break
            new_cube = np.asarray(check[0], dtype=float)
            new_dist = math.hypot(float(new_cube[0]) - base_x, float(new_cube[1]) - base_y)
            if new_dist < 0.55:
                ctx['cube_xyz'] = new_cube
                break
            ctx['cube_xyz'] = new_cube
            hook(robot, ctx)
        else:
            break