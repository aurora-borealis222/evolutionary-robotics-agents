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
    grasp_z = tz
    chosen_lift_z = tz + 0.10
    grasped = False

    robot.open()
    for dx in (0.025, 0.035, 0.045, 0.055, 0.065):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.08, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (tz, tz + 0.004):
                    if robot.move([cand_x, grasp_y, gz], 0.0):
                        grasp_dx = dx
                        grasp_z = gz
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
        for lz in (tz + 0.08, tz + 0.12):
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

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])

    curr_xyz = ctx.get('tcp_xyz', np.array([float(ctx['tool_xyz'][0]) + ctx['grasp_dx'], float(ctx['tool_xyz'][1]), lift_z], dtype=float))
    curr_yaw = float(ctx.get('tcp_yaw', 0.0))

    primary_cands = []
    for margin in (0.025, 0.018, 0.012, 0.006):
        hdy = 0.0625
        cube_r = 0.02
        hx = cx + cube_r + margin
        hy = cy
        tcp_x = hx - hook_dx_inner
        tcp_y = hy - hdy
        dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
        primary_cands.append((dist, tcp_x, tcp_y, 0.0, hdy, margin))

    fallback_cands = []
    yaws = (-0.15, -0.25, -0.35, -0.45, 0.15, 0.25, 0.0)
    if cy >= 0.0:
        hdy_choices = (0.0625, 0.072, 0.076)
    else:
        hdy_choices = (0.0625, 0.053, 0.049)

    for yaw in yaws:
        cyaw = math.cos(yaw)
        syaw = math.sin(yaw)
        cube_r = 0.02 * (abs(cyaw) + abs(syaw))
        hdy_min = 0.028 + cube_r
        hdy_max = 0.097 - cube_r
        for hdy_raw in hdy_choices:
            hdy = max(hdy_min, min(hdy_max, hdy_raw))
            for margin in (0.022, 0.014, 0.006):
                if yaw == 0.0 and hdy == 0.0625 and margin in (0.022, 0.014, 0.006):
                    continue
                hx = cx + (cube_r + margin) * cyaw
                hy = cy + (cube_r + margin) * syaw
                wx = hook_dx_inner * cyaw - hdy * syaw
                wy = hook_dx_inner * syaw + hdy * cyaw
                tcp_x = hx - wx
                tcp_y = hy - wy
                dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
                fallback_cands.append((dist, tcp_x, tcp_y, yaw, hdy, margin))

    fallback_cands.sort(key=lambda item: (round(item[0], 3), -item[5], abs(item[3])))
    all_cands = primary_cands + fallback_cands[:16]

    hook_x = None
    hook_y = None
    hook_yaw = 0.0
    chosen_hdy = 0.0625
    chosen_lift_z = lift_z
    lift_heights = [lift_z]
    for alt_lz in (tz + 0.08, tz + 0.12):
        if abs(alt_lz - lift_z) > 0.01:
            lift_heights.append(alt_lz)

    for idx, (dist, cand_x, cand_y, yaw, hdy, margin) in enumerate(all_cands):
        ok_lift = False
        used_lz = lift_z
        lz_list = lift_heights if idx < 4 else (lift_z, tz + 0.08)
        for lz in lz_list:
            if robot.move([cand_x, cand_y, lz], yaw):
                used_lz = lz
                ok_lift = True
                break
            if math.hypot(cand_x - curr_xyz[0], cand_y - curr_xyz[1]) > 0.12:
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
            if robot.move([cand_x, cand_y, down_z], yaw):
                hook_x = cand_x
                hook_y = cand_y
                hook_yaw = yaw
                chosen_hdy = hdy
                chosen_lift_z = used_lz
                curr_xyz = np.array([cand_x, cand_y, down_z], dtype=float)
                break
            robot.move([cand_x, cand_y, used_lz], yaw)

    if hook_x is None:
        hook_yaw = 0.0
        chosen_hdy = 0.0625
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        hook_y = cy - chosen_hdy
        if robot.move([hook_x, hook_y, down_z], hook_yaw):
            curr_xyz = np.array([hook_x, hook_y, down_z], dtype=float)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_dy'] = chosen_hdy
    ctx['lift_z'] = chosen_lift_z
    ctx['tcp_xyz'] = curr_xyz
    ctx['tcp_yaw'] = hook_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_dy = ctx['hook_dy']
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
        cube_r = 0.02 * (abs(cyaw) + abs(syaw))
        est_cx = hook_x + wx - (cube_r + 0.015) * cyaw
        est_cy = hook_y + wy - (cube_r + 0.015) * syaw

        desired_dist = 0.42
        max_pull = 0.55
        pull_dist = 0.0
        while pull_dist < max_pull:
            next_d = pull_dist + 0.05
            nx_c = est_cx + dir_x * next_d
            ny_c = est_cy + dir_y * next_d
            dist_c = math.hypot(nx_c - base_x, ny_c - base_y)
            pull_dist = next_d
            if dist_c <= desired_dist or nx_c <= -0.35 or abs(ny_c) >= 0.36:
                break

        steps = max(1, int(math.ceil(pull_dist / 0.05)))
        curr_x = hook_x
        curr_y = hook_y
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x + dir_x * pull_dist * frac
            ny = hook_y + dir_y * pull_dist * frac
            if robot.move([nx, ny, down_z], hook_yaw):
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
            retreat_x = float(ctx['tool_xyz'][0]) + ctx['grasp_dx']
            retreat_y = float(ctx['tool_xyz'][1])
            if robot.move([retreat_x, retreat_y, tz + 0.14], 0.0):
                ctx['tcp_xyz'] = np.array([retreat_x, retreat_y, tz + 0.14], dtype=float)
                ctx['tcp_yaw'] = 0.0
            res = robot.find_color('blue')
        if res is None:
            break

        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        retry_cands = []
        for margin in (0.025, 0.016, 0.008):
            hdy = 0.0625
            retry_cands.append((ncx + 0.02 + margin - hook_dx_inner, ncy - hdy, 0.0, hdy))
        for yaw in (-0.2, -0.35, 0.2):
            ryaw_c = math.cos(yaw)
            ryaw_s = math.sin(yaw)
            cr = 0.02 * (abs(ryaw_c) + abs(ryaw_s))
            hdy = 0.0625
            hx = ncx + (cr + 0.018) * ryaw_c
            hy = ncy + (cr + 0.018) * ryaw_s
            rwx = hook_dx_inner * ryaw_c - hdy * ryaw_s
            rwy = hook_dx_inner * ryaw_s + hdy * ryaw_c
            retry_cands.append((hx - rwx, hy - rwy, yaw, hdy))

        rehooked = False
        for cand_x, cand_y, yaw, hdy in retry_cands:
            if robot.move([cand_x, cand_y, lift_z], yaw) and robot.move([cand_x, cand_y, down_z], yaw):
                hook_x = cand_x
                hook_y = cand_y
                hook_yaw = yaw
                hook_dy = hdy
                ctx['tcp_xyz'] = np.array([hook_x, hook_y, down_z], dtype=float)
                ctx['tcp_yaw'] = hook_yaw
                rehooked = True
                break
        if not rehooked:
            break