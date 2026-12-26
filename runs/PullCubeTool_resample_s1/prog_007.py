def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        return False
    cube_xyz = np.asarray(cube_res[0], dtype=float).reshape(3)

    pts = robot.color_points('red')
    tool_xyz = None
    if pts is not None:
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0:
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            pts = pts[(pts[:, 2] > -0.02) & (pts[:, 2] < 0.08)]
        if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 10:
            med_xy = np.median(pts[:, :2], axis=0)
            dists = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
            pts = pts[dists < 0.25]

        if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 10:
            z_top = float(np.percentile(pts[:, 2], 97))
            top = pts[pts[:, 2] >= z_top - 0.01]
            if len(top) < 20:
                top = pts

            x_min = float(np.percentile(top[:, 0], 0.5))
            x_max = float(np.percentile(top[:, 0], 99.5))
            x_span = x_max - x_min
            if 0.15 <= x_span <= 0.25:
                tx = 0.5 * (x_min + (x_max - 0.2))
            else:
                tx = x_min

            handle = top[(top[:, 0] >= tx + 0.01) & (top[:, 0] <= tx + 0.135)]
            if len(handle) >= 5:
                hy_min = float(np.percentile(handle[:, 1], 1))
                hy_max = float(np.percentile(handle[:, 1], 99))
                ty = 0.5 * (hy_min + hy_max)
            else:
                y_min_all = float(np.percentile(top[:, 1], 0.5))
                ty = y_min_all + 0.025

            if abs(z_top - 0.05) < 0.008:
                tz = 0.025
            else:
                tz = z_top - 0.025

            tool_xyz = np.array([tx, ty, tz], dtype=float)

    if tool_xyz is None:
        tool_res = robot.find_color('red')
        if tool_res is None:
            return False
        raw = np.asarray(tool_res[0], dtype=float).reshape(3)
        tool_xyz = np.array([raw[0] - 0.1, raw[1], 0.025], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = cube_xyz
    return True


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float).reshape(3)
    grasp_offset_x = 0.030
    grasp_x = float(tool_xyz[0]) + grasp_offset_x
    grasp_y = float(tool_xyz[1])
    grasp_z = float(tool_xyz[2])
    lift_z = grasp_z + 0.085

    ctx['grasp_offset_x'] = grasp_offset_x
    ctx['grasp_z'] = grasp_z

    robot.open()
    ok = robot.move(np.array([grasp_x, grasp_y, grasp_z + 0.12], dtype=float), 0.0)
    if ok is False:
        return False
    ok = robot.move(np.array([grasp_x, grasp_y, grasp_z], dtype=float), 0.0)
    if ok is False:
        return False
    robot.close()
    ok = robot.move(np.array([grasp_x, grasp_y, lift_z], dtype=float), 0.0)
    if ok is False:
        return False
    return True


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float).reshape(3)
    cx = float(cube_xyz[0])
    cy = float(cube_xyz[1])
    grasp_offset_x = float(ctx.get('grasp_offset_x', 0.030))
    grasp_z = float(ctx.get('grasp_z', 0.025))

    hook_tcp_y = cy - 0.060
    z_hook = grasp_z + 0.005

    chosen_x = None
    chosen_z_high = None
    for z_offset in (0.085, 0.065):
        z_high = grasp_z + z_offset
        for gap in (0.035, 0.025, 0.015, 0.008):
            cand_x = cx + 0.020 + gap - 0.150 + grasp_offset_x
            ok = robot.move(np.array([cand_x, hook_tcp_y, z_high], dtype=float), 0.0)
            if ok is not False:
                chosen_x = cand_x
                chosen_z_high = z_high
                break
        if chosen_x is not None:
            break

    if chosen_x is None:
        return False

    ok = robot.move(np.array([chosen_x, hook_tcp_y, z_hook], dtype=float), 0.0)
    if ok is False:
        return False

    ctx['hook_tcp_xyz'] = np.array([chosen_x, hook_tcp_y, z_hook], dtype=float)
    ctx['z_high'] = chosen_z_high
    return True


def pull(robot, ctx):
    base_x = -0.615
    grasp_offset_x = float(ctx.get('grasp_offset_x', 0.030))
    grasp_z = float(ctx.get('grasp_z', 0.025))
    z_high = float(ctx.get('z_high', grasp_z + 0.085))
    z_hook = grasp_z + 0.005

    hook_tcp_xyz = np.asarray(ctx['hook_tcp_xyz'], dtype=float).reshape(3)
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float).reshape(3)

    def pull_along_x(start_x, tcp_y, cube_y):
        max_dx = math.sqrt(max(0.0, 0.45 * 0.45 - cube_y * cube_y))
        target_cube_x = min(-0.20, base_x + max_dx)
        target_cube_x = max(target_cube_x, -0.35)
        target_tcp_x = target_cube_x + 0.020 - 0.150 + grasp_offset_x

        if target_tcp_x < start_x:
            dist = start_x - target_tcp_x
            n_steps = max(2, int(math.ceil(dist / 0.04)))
            cur_x = start_x
            for i in range(1, n_steps + 1):
                next_x = start_x + (target_tcp_x - start_x) * (float(i) / float(n_steps))
                ok = robot.move(np.array([next_x, tcp_y, z_hook], dtype=float), 0.0)
                if ok is False:
                    return cur_x
                cur_x = next_x
            return cur_x
        return start_x

    end_x = pull_along_x(float(hook_tcp_xyz[0]), float(hook_tcp_xyz[1]), float(cube_xyz[1]))
    robot.move(np.array([end_x, float(hook_tcp_xyz[1]), z_high], dtype=float), 0.0)

    check = robot.find_color('blue')
    if check is not None:
        cnow = np.asarray(check[0], dtype=float).reshape(3)
        dist_now = math.hypot(float(cnow[0]) - base_x, float(cnow[1]))
        if dist_now >= 0.55:
            retry_y = float(cnow[1]) - 0.060
            retry_x = None
            for gap in (0.035, 0.025, 0.015, 0.008):
                cand_x = float(cnow[0]) + 0.020 + gap - 0.150 + grasp_offset_x
                ok = robot.move(np.array([cand_x, retry_y, z_high], dtype=float), 0.0)
                if ok is not False:
                    retry_x = cand_x
                    break
            if retry_x is not None:
                ok = robot.move(np.array([retry_x, retry_y, z_hook], dtype=float), 0.0)
                if ok is not False:
                    end_x = pull_along_x(retry_x, retry_y, float(cnow[1]))
                    robot.move(np.array([end_x, retry_y, z_high], dtype=float), 0.0)

    return True