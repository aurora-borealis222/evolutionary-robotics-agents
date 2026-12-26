def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    z_top = float(np.percentile(pts[:, 2], 98))
    top = pts[(pts[:, 2] >= z_top - 0.015) & (pts[:, 2] <= z_top + 0.012)]
    if len(top) < 10:
        top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 10:
        top = pts

    x_min = float(np.percentile(top[:, 0], 0.5))
    x_max = float(np.percentile(top[:, 0], 99.5))
    y_min_all = float(np.percentile(top[:, 1], 0.5))
    y_max_all = float(np.percentile(top[:, 1], 99.5))

    handle = top[(top[:, 0] >= x_min + 0.005) & (top[:, 0] <= x_min + 0.13)]
    if len(handle) < 10:
        handle = top[top[:, 0] < x_max - 0.06]
    used_handle = False
    tool_y = 0.0
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        if 0.03 <= (hy_max - hy_min) <= 0.075:
            tool_y = 0.5 * (hy_min + hy_max)
            used_handle = True
            if (y_max_all - y_min_all) >= 0.105:
                hook_y_est = y_max_all - 0.1
                if abs(hook_y_est - tool_y) <= 0.015:
                    tool_y = 0.7 * tool_y + 0.3 * hook_y_est
    if not used_handle:
        tool_y = 0.5 * ((y_min_all + 0.025) + (y_max_all - 0.1))

    hook_pts = top[top[:, 1] > tool_y + 0.035]
    has_hook_x = False
    hook_tool_x = x_min
    if len(hook_pts) >= 5:
        hx_min = float(np.percentile(hook_pts[:, 0], 1.0))
        hx_max = float(np.percentile(hook_pts[:, 0], 99.0))
        if 0.03 <= (hx_max - hx_min) <= 0.075:
            hook_tool_x = 0.5 * ((hx_min - 0.15) + (hx_max - 0.2))
            has_hook_x = True

    if (x_max - x_min) >= 0.175:
        tool_x = 0.5 * (x_min + (x_max - 0.2))
        if has_hook_x and abs(hook_tool_x - tool_x) <= 0.015:
            tool_x = 0.75 * tool_x + 0.25 * hook_tool_x
    elif has_hook_x:
        tool_x = hook_tool_x
    else:
        tool_x = x_min

    top_strict = pts[(pts[:, 2] >= z_top - 0.008) & (pts[:, 2] <= z_top + 0.008)]
    if len(top_strict) >= 10:
        tool_z = float(np.median(top_strict[:, 2]) - 0.025)
    else:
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
            btop = bpts[(bpts[:, 2] >= bz_top - 0.012) & (bpts[:, 2] <= bz_top + 0.01)]
            if len(btop) >= 5:
                bcx = 0.5 * (float(np.percentile(btop[:, 0], 2)) + float(np.percentile(btop[:, 0], 98)))
                bcy = 0.5 * (float(np.percentile(btop[:, 1], 2)) + float(np.percentile(btop[:, 1], 98)))
                bcz = float(np.median(btop[:, 2]) - 0.02)
                ctx['cube_xyz'] = np.array([bcx, bcy, bcz], dtype=float)
            else:
                ctx['cube_xyz'] = np.median(bpts, axis=0)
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
    for dx in (0.025, 0.020, 0.035, 0.045, 0.055, 0.065):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.08, tz + 0.12, tz + 0.14):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (tz, tz + 0.004, tz + 0.010):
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
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])

    curr_xyz = ctx.get(
        'tcp_xyz',
        np.array([float(ctx['tool_xyz'][0]) + ctx['grasp_dx'], float(ctx['tool_xyz'][1]), lift_z], dtype=float),
    )
    curr_yaw = float(ctx.get('tcp_yaw', 0.0))

    alpha = math.atan2(cy - base_y, cx - base_x)
    phi = math.atan2(0.0625, hook_dx_inner)
    opt_yaw = max(-0.90, min(0.50, alpha - phi))

    yaw_list = [round(opt_yaw, 2), -0.15, -0.25, -0.35, -0.45, -0.55, -0.65, -0.75, 0.15, 0.25, 0.35, 0.45]
    seen_yaws = []
    for yv in yaw_list:
        if all(abs(yv - sy) > 0.04 for sy in seen_yaws):
            seen_yaws.append(yv)

    primary_cands = []
    cube_r0 = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))
    hdy_max0 = max(0.030 + cube_r0, min(0.085, 0.10 - 0.5 * cube_r0))
    hdy0 = max(0.030 + cube_r0, min(hdy_max0, 0.0625))
    for margin in (0.028, 0.022, 0.016):
        hx = cx + cube_r0 + margin
        hy = cy
        tcp_x = hx - hook_dx_inner
        tcp_y = hy - hdy0
        dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
        primary_cands.append((dist, tcp_x, tcp_y, 0.0, hdy0, cube_r0 + margin))

    comfort_cands = []
    tight_cands = []
    if cy >= 0.0:
        hdy_choices = (0.0625, 0.072, 0.078)
    else:
        hdy_choices = (0.0625, 0.056, 0.052)

    for yaw in seen_yaws + [0.0]:
        cyaw = math.cos(yaw)
        syaw = math.sin(yaw)
        rel_yaw = cube_yaw - yaw
        cube_r = 0.02 * (abs(math.cos(rel_yaw)) + abs(math.sin(rel_yaw)))
        hdy_min = 0.030 + cube_r
        hdy_max = max(hdy_min, min(0.085, 0.10 - 0.5 * cube_r))
        used_hdys = []
        for hdy_raw in hdy_choices:
            hdy = max(hdy_min, min(hdy_max, hdy_raw))
            if all(abs(hdy - uh) > 0.004 for uh in used_hdys):
                used_hdys.append(hdy)
        for hdy in used_hdys:
            wx = hook_dx_inner * cyaw - hdy * syaw
            wy = hook_dx_inner * syaw + hdy * cyaw
            for margin in (0.026, 0.018, 0.012):
                hx = cx + (cube_r + margin) * cyaw
                hy = cy + (cube_r + margin) * syaw
                tcp_x = hx - wx
                tcp_y = hy - wy
                dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
                comfort_cands.append((dist, tcp_x, tcp_y, yaw, hdy, cube_r + margin))
            for margin in (0.007,):
                hx = cx + (cube_r + margin) * cyaw
                hy = cy + (cube_r + margin) * syaw
                tcp_x = hx - wx
                tcp_y = hy - wy
                dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
                tight_cands.append((dist, tcp_x, tcp_y, yaw, hdy, cube_r + margin))

    comfort_cands.sort(key=lambda item: (round(item[0], 3), -item[5], abs(item[3])))
    tight_cands.sort(key=lambda item: (round(item[0], 3), abs(item[3])))
    all_cands = primary_cands + comfort_cands[:24] + tight_cands[:10]

    hook_x = None
    hook_y = None
    hook_yaw = 0.0
    chosen_hdy = 0.0625
    chosen_lift_z = lift_z
    chosen_down_z = down_z
    chosen_offset = cube_r0 + 0.02

    lift_heights = [lift_z]
    for alt_lz in (tz + 0.08, tz + 0.12, tz + 0.14):
        if abs(alt_lz - lift_z) > 0.01:
            lift_heights.append(alt_lz)

    down_heights = [down_z, down_z + 0.005]
    if down_z - 0.003 >= tz + 0.003:
        down_heights.append(down_z - 0.003)

    for idx, (dist, cand_x, cand_y, yaw, hdy, offset) in enumerate(all_cands):
        ok_lift = False
        used_lz = lift_z
        lz_list = lift_heights if idx < 6 else (lift_z, tz + 0.08)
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
            went_down = False
            for dz in down_heights:
                if robot.move([cand_x, cand_y, dz], yaw):
                    hook_x = cand_x
                    hook_y = cand_y
                    hook_yaw = yaw
                    chosen_hdy = hdy
                    chosen_lift_z = used_lz
                    chosen_down_z = dz
                    chosen_offset = offset
                    curr_xyz = np.array([cand_x, cand_y, dz], dtype=float)
                    went_down = True
                    break
            if went_down:
                break
            robot.move([cand_x, cand_y, used_lz], yaw)

    if hook_x is None:
        fb_yaw = 0.0
        fb_x = cx + cube_r0 + 0.018 - hook_dx_inner
        fb_y = cy - hdy0
        for lz in lift_heights:
            if robot.move([fb_x, fb_y, lz], fb_yaw):
                for dz in down_heights:
                    if robot.move([fb_x, fb_y, dz], fb_yaw):
                        hook_x = fb_x
                        hook_y = fb_y
                        hook_yaw = fb_yaw
                        chosen_hdy = hdy0
                        chosen_lift_z = lz
                        chosen_down_z = dz
                        chosen_offset = cube_r0 + 0.018
                        curr_xyz = np.array([fb_x, fb_y, dz], dtype=float)
                        break
                if hook_x is not None:
                    break

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_dy'] = chosen_hdy
    ctx['hook_offset'] = chosen_offset
    ctx['lift_z'] = chosen_lift_z
    ctx['active_down_z'] = chosen_down_z
    ctx['tcp_xyz'] = curr_xyz
    ctx['tcp_yaw'] = hook_yaw


def pull(robot, ctx):
    if ctx.get('hook_x') is None or ctx.get('hook_y') is None:
        return

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_dy = ctx['hook_dy']
    hook_offset = float(ctx.get('hook_offset', 0.035))
    down_z = float(ctx.get('active_down_z', ctx['down_z']))
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])

    lift_heights = [lift_z]
    for alt_lz in (tz + 0.08, tz + 0.12, tz + 0.14):
        if abs(alt_lz - lift_z) > 0.01:
            lift_heights.append(alt_lz)

    for attempt in range(4):
        cyaw = math.cos(hook_yaw)
        syaw = math.sin(hook_yaw)

        wx = hook_dx_inner * cyaw - hook_dy * syaw
        wy = hook_dx_inner * syaw + hook_dy * cyaw
        est_cx = hook_x + wx - hook_offset * cyaw
        est_cy = hook_y + wy - hook_offset * syaw

        to_base_x = base_x - est_cx
        to_base_y = base_y - est_cy
        to_base_len = math.hypot(to_base_x, to_base_y)
        used_base_dir = False
        if to_base_len > 1e-6:
            bx = to_base_x / to_base_len
            by = to_base_y / to_base_len
            blx = bx * cyaw + by * syaw
            bly = -bx * syaw + by * cyaw
            if blx < -0.70 and bly <= 0.01:
                dir_x = bx
                dir_y = by
                used_base_dir = True
            else:
                dir_x = -cyaw
                dir_y = -syaw
        else:
            dir_x = -cyaw
            dir_y = -syaw

        dir_options = [(dir_x, dir_y)]
        if used_base_dir:
            dir_options.append((-cyaw, -syaw))

        curr_x = hook_x
        curr_y = hook_y
        for d_x, d_y in dir_options:
            desired_dist = 0.42
            max_pull = 0.55
            pull_dist = 0.0
            while pull_dist < max_pull:
                next_d = pull_dist + 0.04
                nx_c = est_cx + d_x * next_d
                ny_c = est_cy + d_y * next_d
                dist_c = math.hypot(nx_c - base_x, ny_c - base_y)
                pull_dist = next_d
                moving_out_y = abs(ny_c) > abs(est_cy)
                if dist_c <= desired_dist or nx_c <= -0.35 or (moving_out_y and abs(ny_c) >= 0.36):
                    break

            steps = max(1, int(math.ceil(pull_dist / 0.04)))
            step_len = pull_dist / float(steps)
            for i in range(1, steps + 1):
                nx = hook_x + d_x * step_len * i
                ny = hook_y + d_y * step_len * i
                if robot.move([nx, ny, down_z], hook_yaw):
                    curr_x = nx
                    curr_y = ny
                else:
                    hx = curr_x + d_x * 0.5 * step_len
                    hy = curr_y + d_y * 0.5 * step_len
                    if robot.move([hx, hy, down_z], hook_yaw):
                        curr_x = hx
                        curr_y = hy
                    break
            if math.hypot(curr_x - hook_x, curr_y - hook_y) > 0.01:
                break

        robot.move([curr_x, curr_y, lift_z], hook_yaw)
        curr_xyz = np.array([curr_x, curr_y, lift_z], dtype=float)
        curr_yaw = hook_yaw

        retreats = [
            (curr_x, curr_y - 0.12, lift_z),
            (curr_x, curr_y + 0.12, lift_z),
            (curr_x + 0.08, curr_y, lift_z),
            (curr_x, curr_y, tz + 0.15),
        ]
        for rx, ry, rz in retreats:
            if robot.move([rx, ry, rz], hook_yaw):
                curr_xyz = np.array([rx, ry, rz], dtype=float)
                ctx['tcp_xyz'] = curr_xyz
                ctx['tcp_yaw'] = hook_yaw
                break

        res = robot.find_color('blue')
        if res is None:
            retreat_x = float(ctx['tool_xyz'][0]) + ctx['grasp_dx']
            retreat_y = float(ctx['tool_xyz'][1])
            if robot.move([retreat_x, retreat_y, tz + 0.14], 0.0):
                curr_xyz = np.array([retreat_x, retreat_y, tz + 0.14], dtype=float)
                curr_yaw = 0.0
                ctx['tcp_xyz'] = curr_xyz
                ctx['tcp_yaw'] = 0.0
            res = robot.find_color('blue')
        if res is None:
            break

        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        ncyaw = float(new_cube_yaw)
        ctx['cube_xyz'] = np.array(new_cube_xyz, dtype=float)
        ctx['cube_yaw'] = ncyaw

        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 3:
            break

        retry_cands = []
        cr0 = 0.02 * (abs(math.cos(ncyaw)) + abs(math.sin(ncyaw)))
        hdy_max0 = max(0.030 + cr0, min(0.085, 0.10 - 0.5 * cr0))
        hdy0 = max(0.030 + cr0, min(hdy_max0, 0.0625))
        for margin in (0.026, 0.018, 0.010):
            retry_cands.append((ncx + cr0 + margin - hook_dx_inner, ncy - hdy0, 0.0, hdy0, cr0 + margin))

        alpha = math.atan2(ncy - base_y, ncx - base_x)
        phi = math.atan2(0.0625, hook_dx_inner)
        opt_yaw = max(-0.85, min(0.45, alpha - phi))
        for yaw in (opt_yaw, -0.20, -0.40, -0.60, 0.20, 0.35):
            ryaw_c = math.cos(yaw)
            ryaw_s = math.sin(yaw)
            rel_y = ncyaw - yaw
            cr = 0.02 * (abs(math.cos(rel_y)) + abs(math.sin(rel_y)))
            hdy_max = max(0.030 + cr, min(0.085, 0.10 - 0.5 * cr))
            hdy = max(0.030 + cr, min(hdy_max, 0.0625))
            hx = ncx + (cr + 0.020) * ryaw_c
            hy = ncy + (cr + 0.020) * ryaw_s
            rwx = hook_dx_inner * ryaw_c - hdy * ryaw_s
            rwy = hook_dx_inner * ryaw_s + hdy * ryaw_c
            retry_cands.append((hx - rwx, hy - rwy, yaw, hdy, cr + 0.020))

        rehooked = False
        down_choices = (ctx['down_z'], ctx['down_z'] + 0.005)
        for cand_x, cand_y, yaw, hdy, offset in retry_cands:
            ok_lift = False
            used_lz = lift_z
            for lz in lift_heights:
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
                for dz in down_choices:
                    if robot.move([cand_x, cand_y, dz], yaw):
                        hook_x = cand_x
                        hook_y = cand_y
                        hook_yaw = yaw
                        hook_dy = hdy
                        hook_offset = offset
                        lift_z = used_lz
                        down_z = dz
                        curr_xyz = np.array([hook_x, hook_y, down_z], dtype=float)
                        ctx['tcp_xyz'] = curr_xyz
                        ctx['tcp_yaw'] = hook_yaw
                        rehooked = True
                        break
                if rehooked:
                    break
                robot.move([cand_x, cand_y, used_lz], yaw)
        if not rehooked:
            break