def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    z_top = float(np.percentile(pts[:, 2], 98))
    top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 10:
        top = pts

    x_min = float(np.percentile(top[:, 0], 0.5))
    x_max = float(np.percentile(top[:, 0], 99.5))
    tool_x = 0.5 * (x_min + (x_max - 0.2))

    handle = top[top[:, 0] < x_max - 0.06]
    used_handle = False
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        if 0.03 <= (hy_max - hy_min) <= 0.075:
            tool_y = 0.5 * (hy_min + hy_max)
            used_handle = True
    if not used_handle:
        y_min = float(np.percentile(top[:, 1], 0.5))
        y_max = float(np.percentile(top[:, 1], 99.5))
        tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

    tool_z = float(np.median(top[:, 2]) - 0.025)

    ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    ctx['tool_yaw'] = 0.0

    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz, cube_yaw = cube_res
        ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)
    else:
        bpts = robot.color_points('blue')
        if bpts is not None and len(bpts) > 0:
            bpts = np.asarray(bpts, dtype=float)
            bz_top = float(np.percentile(bpts[:, 2], 95))
            btop = bpts[bpts[:, 2] >= bz_top - 0.015]
            if len(btop) < 5:
                btop = bpts
            ctx['cube_xyz'] = np.array([
                float(np.median(btop[:, 0])),
                float(np.median(btop[:, 1])),
                float(np.median(btop[:, 2]) - 0.02),
            ], dtype=float)
            ctx['cube_yaw'] = 0.0
        else:
            ctx['cube_xyz'] = None
            ctx['cube_yaw'] = 0.0


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])

    grasp_dx = 0.025
    grasp_y = ty
    chosen_lift_z = tz + 0.10
    grasped = False

    robot.open()
    for dx in (0.025, 0.035, 0.045, 0.055, 0.065):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.08, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (tz, tz + 0.004, tz + 0.008):
                    if robot.move([cand_x, grasp_y, gz], 0.0):
                        grasp_dx = dx
                        chosen_lift_z = lz
                        grasped = True
                        break
                if grasped:
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if grasped:
            break

    robot.close()
    if not robot.move([tx + grasp_dx, grasp_y, chosen_lift_z], 0.0):
        for lz in (tz + 0.08, tz + 0.12, tz + 0.14):
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008
    ctx['tcp_xyz'] = np.array([tx + grasp_dx, grasp_y, chosen_lift_z], dtype=float)
    ctx['tcp_yaw'] = 0.0


def build_hook_candidates(cx, cy, cube_yaw, hook_dx_inner, base_x, base_y):
    primary_cands = []
    for margin in (0.026, 0.018, 0.012, 0.008):
        hdy = 0.0625
        cube_r = 0.02
        hx = cx + cube_r + margin
        hy = cy
        tcp_x = hx - hook_dx_inner
        tcp_y = hy - hdy
        dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
        primary_cands.append((dist, tcp_x, tcp_y, 0.0, hdy, cube_r + margin))

    theta_base = math.atan2(cy - base_y, cx - base_x)
    alpha_mid = math.atan2(0.0625, hook_dx_inner)
    yaw_opt = max(-1.1, min(0.6, theta_base - alpha_mid))

    raw_yaws = [
        yaw_opt,
        yaw_opt - 0.12,
        yaw_opt + 0.12,
        max(-1.1, min(0.6, theta_base)),
        -0.15, -0.25, -0.35, -0.45, -0.55, -0.65, -0.75, -0.85, -0.95,
        0.15, 0.25, 0.35, 0.45,
        0.0,
    ]
    yaws = []
    for y in raw_yaws:
        if y < -1.15 or y > 0.65:
            continue
        if all(abs(y - yy) > 0.05 for yy in yaws):
            yaws.append(y)

    best_per_yaw = []
    extra_cands = []
    for yaw in yaws:
        cyaw = math.cos(yaw)
        syaw = math.sin(yaw)
        align = math.cos(yaw - theta_base)
        if align < 0.5:
            continue
        rel = yaw - cube_yaw
        cube_r_rel = 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))
        cube_r_world = 0.02 * (abs(cyaw) + abs(syaw))
        cube_r = max(cube_r_rel, cube_r_world)
        hdy_min = 0.028 + cube_r
        hdy_max = 0.097 - cube_r

        if yaw < -0.15 or cy >= 0.0:
            hdy_choices = (0.0625, 0.072)
        else:
            hdy_choices = (0.0625, 0.053)

        if hdy_min > hdy_max:
            hdy_list = [0.0625]
        else:
            hdy_list = []
            for hdy_raw in hdy_choices:
                h = max(hdy_min, min(hdy_max, hdy_raw))
                if all(abs(h - hh) > 0.004 for hh in hdy_list):
                    hdy_list.append(h)

        yaw_group = []
        for hdy in hdy_list:
            for margin in (0.024, 0.016, 0.008):
                if abs(yaw) < 1e-6 and abs(hdy - 0.0625) < 1e-6:
                    continue
                offset = cube_r + margin
                hx = cx + offset * cyaw
                hy = cy + offset * syaw
                wx = hook_dx_inner * cyaw - hdy * syaw
                wy = hook_dx_inner * syaw + hdy * cyaw
                tcp_x = hx - wx
                tcp_y = hy - wy
                dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
                yaw_group.append((dist, tcp_x, tcp_y, yaw, hdy, offset))

        if yaw_group:
            yaw_group.sort(key=lambda item: (round(item[0], 3), -item[5]))
            best_per_yaw.append(yaw_group[0])
            extra_cands.extend(yaw_group[1:])

    best_per_yaw.sort(key=lambda item: (round(item[0], 3), -item[5], abs(item[3])))
    extra_cands.sort(key=lambda item: (round(item[0], 3), -item[5], abs(item[3])))
    return primary_cands + best_per_yaw + extra_cands[:16]


def try_hook_pose(robot, all_cands, curr_xyz, curr_yaw, lift_z, tz):
    lift_heights = [lift_z]
    for alt_lz in (tz + 0.08, tz + 0.12, tz + 0.14):
        if abs(alt_lz - lift_z) > 0.01:
            lift_heights.append(alt_lz)
    down_heights = (tz + 0.008, tz + 0.013, tz + 0.018)

    for idx, (dist, cand_x, cand_y, yaw, hdy, offset) in enumerate(all_cands):
        ok_lift = False
        used_lz = lift_z
        lz_list = lift_heights if idx < 6 else (lift_z, tz + 0.08, tz + 0.12)
        for lz in lz_list:
            if robot.move([cand_x, cand_y, lz], yaw):
                used_lz = lz
                ok_lift = True
                break
            if math.hypot(cand_x - float(curr_xyz[0]), cand_y - float(curr_xyz[1])) > 0.12:
                mid_x = 0.5 * (float(curr_xyz[0]) + cand_x)
                mid_y = 0.5 * (float(curr_xyz[1]) + cand_y)
                mid_yaw = 0.5 * (curr_yaw + yaw)
                if robot.move([mid_x, mid_y, lz], mid_yaw):
                    curr_xyz = np.array([mid_x, mid_y, lz], dtype=float)
                    curr_yaw = mid_yaw
                    if robot.move([cand_x, cand_y, lz], yaw):
                        used_lz = lz
                        ok_lift = True
                        break
        if ok_lift:
            curr_xyz = np.array([cand_x, cand_y, used_lz], dtype=float)
            curr_yaw = yaw
            for dz in down_heights:
                if robot.move([cand_x, cand_y, dz], yaw):
                    return (
                        True,
                        cand_x,
                        cand_y,
                        yaw,
                        hdy,
                        offset,
                        used_lz,
                        dz,
                        np.array([cand_x, cand_y, dz], dtype=float),
                        yaw,
                    )
            robot.move([cand_x, cand_y, used_lz], yaw)

    return False, None, None, 0.0, 0.0625, 0.035, lift_z, tz + 0.008, curr_xyz, curr_yaw


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])

    curr_xyz = ctx.get(
        'tcp_xyz',
        np.array([float(ctx['tool_xyz'][0]) + ctx['grasp_dx'], float(ctx['tool_xyz'][1]), lift_z], dtype=float),
    )
    curr_yaw = float(ctx.get('tcp_yaw', 0.0))

    all_cands = build_hook_candidates(cx, cy, cube_yaw, hook_dx_inner, base_x, base_y)
    ok, hook_x, hook_y, hook_yaw, chosen_hdy, chosen_offset, chosen_lift_z, chosen_down_z, curr_xyz, curr_yaw = (
        try_hook_pose(robot, all_cands, curr_xyz, curr_yaw, lift_z, tz)
    )

    if not ok:
        hook_yaw = 0.0
        chosen_hdy = 0.0625
        chosen_offset = 0.035
        hook_x = cx + chosen_offset - hook_dx_inner
        hook_y = cy - chosen_hdy
        chosen_down_z = tz + 0.008
        if robot.move([hook_x, hook_y, chosen_down_z], hook_yaw):
            curr_xyz = np.array([hook_x, hook_y, chosen_down_z], dtype=float)
            curr_yaw = hook_yaw

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_dy'] = chosen_hdy
    ctx['hook_offset'] = chosen_offset
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z
    ctx['tcp_xyz'] = curr_xyz
    ctx['tcp_yaw'] = curr_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_dy = ctx['hook_dy']
    hook_offset = float(ctx.get('hook_offset', 0.035))
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])

    for attempt in range(3):
        cyaw = math.cos(hook_yaw)
        syaw = math.sin(hook_yaw)
        dir_x = -cyaw
        dir_y = -syaw

        wx = hook_dx_inner * cyaw - hook_dy * syaw
        wy = hook_dx_inner * syaw + hook_dy * cyaw
        est_cx = hook_x + wx - hook_offset * cyaw
        est_cy = hook_y + wy - hook_offset * syaw

        desired_dist = 0.42
        max_pull = 0.60
        pull_dist = 0.0
        while pull_dist < max_pull:
            prev_abs_y = abs(est_cy + dir_y * pull_dist)
            next_d = pull_dist + 0.05
            nx_c = est_cx + dir_x * next_d
            ny_c = est_cy + dir_y * next_d
            dist_c = math.hypot(nx_c - base_x, ny_c - base_y)
            pull_dist = next_d
            if dist_c <= desired_dist or nx_c <= -0.36 or (abs(ny_c) >= 0.42 and abs(ny_c) > prev_abs_y):
                break

        steps = max(1, int(math.ceil(pull_dist / 0.05)))
        curr_x = hook_x
        curr_y = hook_y
        step_size = pull_dist / float(steps)
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x + dir_x * pull_dist * frac
            ny = hook_y + dir_y * pull_dist * frac
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x = nx
                curr_y = ny
            else:
                half_x = curr_x + dir_x * (0.5 * step_size)
                half_y = curr_y + dir_y * (0.5 * step_size)
                if robot.move([half_x, half_y, down_z], hook_yaw):
                    curr_x = half_x
                    curr_y = half_y
                break

        lifted = False
        for lz in (lift_z, tz + 0.08, tz + 0.12, tz + 0.15):
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                lift_z = lz
                ctx['lift_z'] = lz
                lifted = True
                break

        if lifted:
            retreats = [
                (curr_x, curr_y - 0.12, lift_z),
                (curr_x, curr_y + 0.12, lift_z),
                (curr_x + 0.08, curr_y, lift_z),
                (curr_x, curr_y, tz + 0.15),
            ]
            for rx, ry, rz in retreats:
                if robot.move([rx, ry, rz], hook_yaw):
                    ctx['tcp_xyz'] = np.array([rx, ry, rz], dtype=float)
                    ctx['tcp_yaw'] = hook_yaw
                    break

        res = robot.find_color('blue')
        if res is None:
            retreat_x = float(ctx['tool_xyz'][0]) + ctx['grasp_dx']
            retreat_y = float(ctx['tool_xyz'][1])
            if robot.move([retreat_x, retreat_y, tz + 0.14], 0.0):
                ctx['tcp_xyz'] = np.array([retreat_x, retreat_y, tz + 0.14], dtype=float)
                ctx['tcp_yaw'] = 0.0
            res = robot.find_color('blue')

        if res is not None:
            new_cube_xyz, new_cube_yaw = res[0], float(res[1])
        else:
            bpts = robot.color_points('blue')
            if bpts is not None and len(bpts) > 0:
                bpts = np.asarray(bpts, dtype=float)
                new_cube_xyz = np.median(bpts, axis=0)
                new_cube_yaw = 0.0
            else:
                break

        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        curr_xyz = ctx.get('tcp_xyz', np.array([curr_x, curr_y, lift_z], dtype=float))
        curr_yaw = float(ctx.get('tcp_yaw', hook_yaw))
        retry_cands = build_hook_candidates(ncx, ncy, new_cube_yaw, hook_dx_inner, base_x, base_y)
        ok, new_hx, new_hy, new_hyaw, new_hdy, new_off, new_lz, new_dz, new_tcp, new_tyaw = (
            try_hook_pose(robot, retry_cands, curr_xyz, curr_yaw, lift_z, tz)
        )
        if not ok:
            break

        hook_x = new_hx
        hook_y = new_hy
        hook_yaw = new_hyaw
        hook_dy = new_hdy
        hook_offset = new_off
        lift_z = new_lz
        down_z = new_dz
        ctx['lift_z'] = lift_z
        ctx['down_z'] = down_z
        ctx['hook_offset'] = hook_offset
        ctx['tcp_xyz'] = new_tcp
        ctx['tcp_yaw'] = new_tyaw