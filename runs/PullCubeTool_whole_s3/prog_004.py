def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is not None and len(pts) > 0:
        pts = np.asarray(pts, dtype=float)
        z_top = float(np.percentile(pts[:, 2], 98))
        top = pts[pts[:, 2] >= z_top - 0.015]
        if len(top) < 10:
            top = pts

        x_min = float(np.percentile(top[:, 0], 1.0))
        x_max = float(np.percentile(top[:, 0], 99.0))
        tool_x = 0.5 * (x_min + (x_max - 0.2))

        handle = top[top[:, 0] < tool_x + 0.14]
        if len(handle) >= 10:
            hy_min = float(np.percentile(handle[:, 1], 1.0))
            hy_max = float(np.percentile(handle[:, 1], 99.0))
            tool_y = 0.5 * (hy_min + hy_max)
        else:
            y_min = float(np.percentile(top[:, 1], 1.0))
            y_max = float(np.percentile(top[:, 1], 99.0))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

        hook_pts = top[top[:, 1] > tool_y + 0.04]
        if len(hook_pts) >= 10:
            hx_min = float(np.percentile(hook_pts[:, 0], 2.0))
            hx_max = float(np.percentile(hook_pts[:, 0], 98.0))
            if 0.035 <= (hx_max - hx_min) <= 0.065:
                tool_x_hook = 0.5 * ((hx_min - 0.15) + (hx_max - 0.20))
                if abs(tool_x_hook - tool_x) < 0.02:
                    tool_x = 0.5 * (tool_x + tool_x_hook)

        tool_z = float(np.median(top[:, 2]) - 0.025)
    else:
        res = robot.find_color('red')
        if res is not None:
            rxyz = np.asarray(res[0], dtype=float)
            tool_x = float(rxyz[0] - 0.10)
            tool_y = float(rxyz[1])
            tool_z = float(rxyz[2])
        else:
            tool_x, tool_y, tool_z = 0.0, 0.0, 0.025

    ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    ctx['tool_yaw'] = 0.0

    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz, cube_yaw = cube_res
        ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)
    else:
        ctx['cube_xyz'] = None
        ctx['cube_yaw'] = 0.0


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])

    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx['cube_xyz']
    far_cube = False
    if cube_xyz is not None:
        cdist = math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y)
        far_cube = cdist > 0.80

    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.095

    dx_order = (0.024, 0.030, 0.038, 0.048) if far_cube else (0.030, 0.024, 0.040, 0.050)

    robot.open()
    grasped = False
    for dx in dx_order:
        cand_x = tx + dx
        if robot.move([cand_x, grasp_y, lift_z], 0.0):
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                grasped = True
                break
            robot.move([cand_x, grasp_y, lift_z], 0.0)
    if not grasped:
        for dx in (0.035, 0.048, 0.024):
            cand_x = tx + dx
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                break

    robot.close()
    lifted = False
    for lz in (lift_z, tz + 0.075, tz + 0.115):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            lift_z = lz
            lifted = True
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['tcp_xyz'] = np.array([tx + grasp_dx, grasp_y, lift_z if lifted else grasp_z], dtype=float)
    ctx['tcp_yaw'] = 0.0
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.007


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        res = robot.find_color('blue')
        if res is None:
            return
        cube_xyz = np.array(res[0], dtype=float)
        ctx['cube_xyz'] = cube_xyz
        ctx['cube_yaw'] = float(res[1])

    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    base_x = -0.615
    base_y = 0.0
    u_inner = float(ctx['hook_dx_inner'])
    lift_z = float(ctx['lift_z'])
    down_z = float(ctx['down_z'])
    tz = float(ctx['tool_xyz'][2])
    cur_xyz = ctx.get('tcp_xyz', ctx['tool_xyz'])
    cur_x, cur_y, cur_z = float(cur_xyz[0]), float(cur_xyz[1]), float(cur_xyz[2])
    cur_yaw = float(ctx.get('tcp_yaw', 0.0))

    phi_cube = math.atan2(cy - base_y, cx - base_x)
    phi_hook = math.atan2(0.0625, u_inner)
    opt_yaw = phi_cube - phi_hook
    opt_yaw = max(-1.05, min(0.60, opt_yaw))

    v_pref = 0.056 if cy < 0.0 else 0.068
    tier1 = []
    for margin in (0.024, 0.016, 0.010):
        for v_hook in (0.0625, v_pref):
            tier1.append((0.0, v_hook, margin))

    tier2 = []
    for yaw_cand in (opt_yaw, 0.7 * opt_yaw, 0.4 * opt_yaw, max(-1.10, opt_yaw - 0.18), min(0.65, opt_yaw + 0.18)):
        for margin in (0.022, 0.014, 0.007):
            for v_hook in (0.0625, 0.055, 0.070):
                tier2.append((yaw_cand, v_hook, margin))

    tier3 = []
    for yaw_cand in (opt_yaw, 0.0, max(-1.15, opt_yaw - 0.25), min(0.65, opt_yaw + 0.20)):
        for v_hook in (0.052, 0.074):
            tier3.append((yaw_cand, v_hook, 0.004))

    def pose_for(yaw, v_hook, margin):
        rel = yaw - cube_yaw
        half_n = 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))
        clearance = half_n + margin
        c = math.cos(yaw)
        s = math.sin(yaw)
        hx = cx + clearance * c
        hy = cy + clearance * s
        tx = hx - (u_inner * c - v_hook * s)
        ty = hy - (u_inner * s + v_hook * c)
        dist = math.hypot(tx - base_x, ty - base_y)
        return tx, ty, dist

    t1_best_dist = min(pose_for(y, v, m)[2] for (y, v, m) in tier1)
    t2_best_dist = min(pose_for(y, v, m)[2] for (y, v, m) in tier2)

    tier2_sorted = sorted(tier2, key=lambda item: pose_for(item[0], item[1], item[2])[2])
    tier3_sorted = sorted(tier3, key=lambda item: pose_for(item[0], item[1], item[2])[2])

    if t1_best_dist > 0.75 and (t1_best_dist - t2_best_dist) > 0.02:
        ordered = tier2_sorted + tier1 + tier3_sorted
    else:
        ordered = tier1 + tier2_sorted + tier3_sorted

    tried = []
    chosen = None
    lz_passes = (lift_z, tz + 0.055, tz + 0.120)

    for lz in lz_passes:
        if chosen is not None:
            break
        for (yaw, v_hook, margin) in ordered:
            tx, ty, dist = pose_for(yaw, v_hook, margin)
            if dist > 0.86:
                continue
            dup = False
            for (px, py, pyaw, plz) in tried:
                if abs(plz - lz) < 0.01 and abs(px - tx) < 0.005 and abs(py - ty) < 0.005 and abs(pyaw - yaw) < 0.04:
                    dup = True
                    break
            if dup:
                continue
            tried.append((tx, ty, yaw, lz))

            moved_up = robot.move([tx, ty, lz], yaw)
            if not moved_up and dist < 0.78 and lz >= tz + 0.055:
                mx = 0.5 * (cur_x + tx)
                my = 0.5 * (cur_y + ty)
                myaw = 0.5 * (cur_yaw + yaw)
                if robot.move([mx, my, lz], myaw):
                    cur_x, cur_y, cur_z, cur_yaw = mx, my, lz, myaw
                    moved_up = robot.move([tx, ty, lz], yaw)

            if moved_up:
                cur_x, cur_y, cur_z, cur_yaw = tx, ty, lz, yaw
                for dz in (down_z, down_z + 0.006):
                    if robot.move([tx, ty, dz], yaw):
                        chosen = (tx, ty, yaw, v_hook, lz, dz)
                        cur_z = dz
                        break
                if chosen is not None:
                    break
            if len(tried) >= 24:
                break

    if chosen is None:
        tx, ty, dist = pose_for(opt_yaw, 0.0625, 0.012)
        robot.move([tx, ty, down_z], opt_yaw)
        chosen = (tx, ty, opt_yaw, 0.0625, lift_z, down_z)

    ctx['hook_x'] = chosen[0]
    ctx['hook_y'] = chosen[1]
    ctx['hook_yaw'] = chosen[2]
    ctx['hook_dy'] = chosen[3]
    ctx['lift_z'] = chosen[4]
    ctx['hook_down_z'] = chosen[5]
    ctx['tcp_xyz'] = np.array([chosen[0], chosen[1], chosen[5]], dtype=float)
    ctx['tcp_yaw'] = chosen[2]


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    u_inner = float(ctx['hook_dx_inner'])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    down_z = float(ctx.get('hook_down_z', ctx['down_z']))
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])

    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        res = robot.find_color('blue')
        if res is None:
            return
        cube_xyz = np.array(res[0], dtype=float)
        ctx['cube_xyz'] = cube_xyz
        ctx['cube_yaw'] = float(res[1])

    est_cx = float(cube_xyz[0])
    est_cy = float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    desired_dist = 0.43

    for attempt in range(3):
        pull_dx = -math.cos(hook_yaw)
        pull_dy = -math.sin(hook_yaw)
        step = 0.045
        curr_x = hook_x
        curr_y = hook_y
        total_s = 0.0

        for step_idx in range(1, 16):
            cur_est_x = est_cx + total_s * pull_dx
            cur_est_y = est_cy + total_s * pull_dy
            cur_dist = math.hypot(cur_est_x - base_x, cur_est_y - base_y)
            if cur_dist <= desired_dist:
                break
            rel_x = cur_est_x - base_x
            rel_y = cur_est_y - base_y
            if rel_x * pull_dx + rel_y * pull_dy >= 0.0:
                break

            next_s = total_s + step
            nx = hook_x + next_s * pull_dx
            ny = hook_y + next_s * pull_dy
            if nx < -0.48 or math.hypot(nx - base_x, ny - base_y) < 0.28:
                break

            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x, curr_y = nx, ny
                total_s = next_s
            else:
                half_s = total_s + 0.02
                hx = hook_x + half_s * pull_dx
                hy = hook_y + half_s * pull_dy
                if robot.move([hx, hy, down_z], hook_yaw):
                    curr_x, curr_y = hx, hy
                    total_s = half_s
                break

        clear_z = lift_z
        for lz in (lift_z, tz + 0.08, tz + 0.12):
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                clear_z = lz
                break

        side_dx = math.sin(hook_yaw) * 0.08
        side_dy = -math.cos(hook_yaw) * 0.08
        if not robot.move([curr_x + side_dx, curr_y + side_dy, clear_z], hook_yaw):
            back_dx = math.cos(hook_yaw) * 0.08
            back_dy = math.sin(hook_yaw) * 0.08
            if not robot.move([curr_x + back_dx, curr_y + back_dy, clear_z], hook_yaw):
                robot.move([curr_x, curr_y, clear_z + 0.04], hook_yaw)

        res = robot.find_color('blue')
        if res is None:
            break
        ncx, ncy = float(res[0][0]), float(res[0][1])
        cube_yaw = float(res[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        est_cx, est_cy = ncx, ncy
        phi_cube = math.atan2(ncy - base_y, ncx - base_x)
        phi_hook = math.atan2(0.0625, u_inner)
        opt_yaw = max(-1.05, min(0.60, phi_cube - phi_hook))

        rehooked = False
        rehook_cands = []
        for ycand in (0.0, opt_yaw, 0.5 * opt_yaw):
            for margin in (0.024, 0.014, 0.006):
                rel = ycand - cube_yaw
                half_n = 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))
                cl = half_n + margin
                c = math.cos(ycand)
                s = math.sin(ycand)
                tx = (ncx + cl * c) - (u_inner * c - 0.0625 * s)
                ty = (ncy + cl * s) - (u_inner * s + 0.0625 * c)
                d = math.hypot(tx - base_x, ty - base_y)
                if d <= 0.85:
                    rehook_cands.append((d, tx, ty, ycand))

        rehook_cands.sort(key=lambda item: item[0])
        for (d, tx, ty, ycand) in rehook_cands:
            if robot.move([tx, ty, clear_z], ycand):
                if robot.move([tx, ty, down_z], ycand):
                    hook_x, hook_y, hook_yaw = tx, ty, ycand
                    rehooked = True
                    break
        if not rehooked:
            break