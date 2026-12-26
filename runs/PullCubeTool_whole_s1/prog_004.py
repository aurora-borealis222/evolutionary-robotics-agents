def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    z_top = float(np.percentile(pts[:, 2], 98))
    top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 10:
        top = pts

    x_min = float(np.percentile(top[:, 0], 0.5))
    x_max = float(np.percentile(top[:, 0], 99.5))
    if (x_max - x_min) > 0.24:
        x_min = float(np.percentile(top[:, 0], 2.0))
        x_max = float(np.percentile(top[:, 0], 98.0))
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
        if (y_max - y_min) > 0.16:
            y_min = float(np.percentile(top[:, 1], 2.0))
            y_max = float(np.percentile(top[:, 1], 98.0))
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


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        ctx['hook_x'] = None
        return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])
    down_heights = (tz + 0.008, tz + 0.015, tz + 0.020)

    curr_xyz = ctx.get(
        'tcp_xyz',
        np.array([float(ctx['tool_xyz'][0]) + ctx['grasp_dx'], float(ctx['tool_xyz'][1]), lift_z], dtype=float),
    )
    curr_yaw = float(ctx.get('tcp_yaw', 0.0))

    primary_cands = []
    cube_r0 = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))
    for margin in (0.026, 0.018, 0.012, 0.006):
        hdy = 0.0625
        hx = cx + cube_r0 + margin
        hy = cy
        tcp_x = hx - hook_dx_inner
        tcp_y = hy - hdy
        dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
        primary_cands.append((dist, tcp_x, tcp_y, 0.0, hdy, margin))

    alpha = math.atan2(cy - base_y, cx - base_x)
    yaw_opt = alpha - math.atan2(0.0625, hook_dx_inner)
    raw_yaws = [yaw_opt + d for d in (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3)]
    raw_yaws.extend([-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3])

    yaws = []
    seen_yaws = set()
    for y in raw_yaws:
        yc = max(-0.85, min(0.55, float(y)))
        key = round(yc / 0.04)
        if abs(yc) < 0.03:
            continue
        if key not in seen_yaws:
            seen_yaws.add(key)
            yaws.append(yc)

    fallback_cands = []
    seen_poses = set()
    for yaw in yaws:
        cyaw = math.cos(yaw)
        syaw = math.sin(yaw)
        rel = cube_yaw - yaw
        cube_r = 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))
        hdy_min = 0.028 + cube_r
        hdy_max = 0.097 - cube_r
        if hdy_min > hdy_max:
            hdy_choices = (0.0625,)
        else:
            if cy >= 0.0:
                hdy_raws = (0.0625, 0.072, 0.077)
            else:
                hdy_raws = (0.0625, 0.053, 0.048)
            hdy_choices = tuple(dict.fromkeys([max(hdy_min, min(hdy_max, h)) for h in hdy_raws]))

        for hdy in hdy_choices:
            for margin in (0.024, 0.016, 0.008):
                hx = cx + (cube_r + margin) * cyaw
                hy = cy + (cube_r + margin) * syaw
                wx = hook_dx_inner * cyaw - hdy * syaw
                wy = hook_dx_inner * syaw + hdy * cyaw
                tcp_x = hx - wx
                tcp_y = hy - wy
                pkey = (round(tcp_x, 3), round(tcp_y, 3), round(yaw, 2))
                if pkey in seen_poses:
                    continue
                seen_poses.add(pkey)
                dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
                fallback_cands.append((dist, tcp_x, tcp_y, yaw, hdy, margin))

    fallback_cands.sort(key=lambda item: (round(item[0], 3), -item[5], abs(item[3])))
    all_cands = primary_cands + fallback_cands[:28]

    hook_x = None
    hook_y = None
    hook_yaw = 0.0
    chosen_hdy = 0.0625
    chosen_lift_z = lift_z
    chosen_down_z = tz + 0.008
    lift_heights = [lift_z]
    for alt_lz in (tz + 0.08, tz + 0.12):
        if abs(alt_lz - lift_z) > 0.01:
            lift_heights.append(alt_lz)

    for idx, (dist, cand_x, cand_y, yaw, hdy, margin) in enumerate(all_cands):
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
            lowered = False
            used_dz = down_heights[0]
            for dz in down_heights:
                if robot.move([cand_x, cand_y, dz], yaw):
                    used_dz = dz
                    lowered = True
                    break
            if lowered:
                hook_x = cand_x
                hook_y = cand_y
                hook_yaw = yaw
                chosen_hdy = hdy
                chosen_lift_z = used_lz
                chosen_down_z = used_dz
                curr_xyz = np.array([cand_x, cand_y, used_dz], dtype=float)
                break
            robot.move([cand_x, cand_y, used_lz], yaw)

    if hook_x is None:
        hook_yaw = 0.0
        chosen_hdy = 0.0625
        hook_x = cx + cube_r0 + 0.015 - hook_dx_inner
        hook_y = cy - chosen_hdy
        for dz in down_heights:
            if robot.move([hook_x, hook_y, dz], hook_yaw):
                chosen_down_z = dz
                curr_xyz = np.array([hook_x, hook_y, dz], dtype=float)
                break

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_dy'] = chosen_hdy
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z
    ctx['tcp_xyz'] = curr_xyz
    ctx['tcp_yaw'] = hook_yaw


def pull(robot, ctx):
    if ctx.get('hook_x') is None:
        return

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_dy = float(ctx['hook_dy'])
    curr_down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    for attempt in range(4):
        cyaw = math.cos(hook_yaw)
        syaw = math.sin(hook_yaw)

        if abs(hook_yaw) < 0.02:
            dir_x = -1.0
            dir_y = 0.0
        elif hook_yaw > 0.0:
            if hook_yaw <= 0.35:
                dir_x = -1.0
                dir_y = 0.0
            else:
                tx_d = -1.0
                ty_d = 0.35
                norm = math.hypot(tx_d, ty_d)
                dir_x = (tx_d * cyaw - ty_d * syaw) / norm
                dir_y = (tx_d * syaw + ty_d * cyaw) / norm
        else:
            dir_x = -cyaw
            dir_y = -syaw

        wx = hook_dx_inner * cyaw - hook_dy * syaw
        wy = hook_dx_inner * syaw + hook_dy * cyaw
        rel = cube_yaw - hook_yaw
        cube_r = 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))
        est_cx = hook_x + wx - (cube_r + 0.015) * cyaw
        est_cy = hook_y + wy - (cube_r + 0.015) * syaw

        desired_dist = 0.42
        max_pull = 0.55
        pull_dist = 0.0
        while pull_dist < max_pull:
            next_d = pull_dist + 0.04
            nx_c = est_cx + dir_x * next_d
            ny_c = est_cy + dir_y * next_d
            dist_c = math.hypot(nx_c - base_x, ny_c - base_y)
            pull_dist = next_d
            if dist_c <= desired_dist or nx_c <= -0.35 or abs(ny_c) >= 0.42:
                break
            if attempt == 0 and hook_yaw < -0.15 and dir_y > 0.0 and ny_c >= 0.35 and dist_c <= 0.72:
                break

        steps = max(1, int(math.ceil(pull_dist / 0.04)))
        curr_x = hook_x
        curr_y = hook_y
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x + dir_x * pull_dist * frac
            ny = hook_y + dir_y * pull_dist * frac
            if robot.move([nx, ny, curr_down_z], hook_yaw):
                curr_x = nx
                curr_y = ny
            elif curr_down_z < tz + 0.014 and robot.move([nx, ny, tz + 0.016], hook_yaw):
                curr_down_z = tz + 0.016
                curr_x = nx
                curr_y = ny
            else:
                break

        robot.move([curr_x, curr_y, lift_z], hook_yaw)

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
            retreat_x = float(ctx['tool_xyz'][0]) + float(ctx['grasp_dx'])
            retreat_y = float(ctx['tool_xyz'][1])
            if robot.move([retreat_x, retreat_y, tz + 0.14], 0.0):
                ctx['tcp_xyz'] = np.array([retreat_x, retreat_y, tz + 0.14], dtype=float)
                ctx['tcp_yaw'] = 0.0
            res = robot.find_color('blue')
        if res is None:
            bpts = robot.color_points('blue')
            if bpts is not None and len(bpts) > 0:
                bpts = np.asarray(bpts, dtype=float)
                new_cube_xyz = np.median(bpts, axis=0)
                new_cube_yaw = cube_yaw
            else:
                break
        else:
            new_cube_xyz, new_cube_yaw = res
            new_cube_yaw = float(new_cube_yaw)

        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        cube_yaw = new_cube_yaw
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.56 or attempt == 3:
            break

        retry_cands = []
        cr0 = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))
        for margin in (0.026, 0.018, 0.010):
            hdy = 0.0625
            retry_cands.append((ncx + cr0 + margin - hook_dx_inner, ncy - hdy, 0.0, hdy))

        alpha = math.atan2(ncy - base_y, ncx - base_x)
        yaw_opt = alpha - math.atan2(0.0625, hook_dx_inner)
        raw_yaws = [yaw_opt, yaw_opt + 0.12, yaw_opt - 0.12, -0.2, -0.35, -0.5, 0.15, 0.25]
        extra = []
        seen_ry = set()
        for ry in raw_yaws:
            ryc = max(-0.85, min(0.55, float(ry)))
            if abs(ryc) < 0.04:
                continue
            rkey = round(ryc / 0.05)
            if rkey in seen_ry:
                continue
            seen_ry.add(rkey)
            rc = math.cos(ryc)
            rs = math.sin(ryc)
            rrel = cube_yaw - ryc
            rcr = 0.02 * (abs(math.cos(rrel)) + abs(math.sin(rrel)))
            hdy = 0.0625
            for margin in (0.022, 0.012):
                hx = ncx + (rcr + margin) * rc
                hy = ncy + (rcr + margin) * rs
                rwx = hook_dx_inner * rc - hdy * rs
                rwy = hook_dx_inner * rs + hdy * rc
                tx_c = hx - rwx
                ty_c = hy - rwy
                extra.append((math.hypot(tx_c - base_x, ty_c - base_y), tx_c, ty_c, ryc, hdy))
        extra.sort(key=lambda item: item[0])
        for _, tx_c, ty_c, ryc, hdy in extra[:14]:
            retry_cands.append((tx_c, ty_c, ryc, hdy))

        rehooked = False
        down_heights = (tz + 0.008, tz + 0.015, tz + 0.020)
        for cand_x, cand_y, yaw, hdy in retry_cands:
            if robot.move([cand_x, cand_y, lift_z], yaw):
                for dz in down_heights:
                    if robot.move([cand_x, cand_y, dz], yaw):
                        hook_x = cand_x
                        hook_y = cand_y
                        hook_yaw = yaw
                        hook_dy = hdy
                        curr_down_z = dz
                        ctx['tcp_xyz'] = np.array([hook_x, hook_y, dz], dtype=float)
                        ctx['tcp_yaw'] = hook_yaw
                        rehooked = True
                        break
                if rehooked:
                    break
                robot.move([cand_x, cand_y, lift_z], yaw)
        if not rehooked:
            break