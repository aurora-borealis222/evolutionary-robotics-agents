def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]

    z_top = float(np.percentile(pts[:, 2], 98))
    top = pts[pts[:, 2] >= z_top - 0.008]
    if len(top) < 15:
        top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 10:
        top = pts

    x_min = float(np.percentile(top[:, 0], 0.5))
    x_max = float(np.percentile(top[:, 0], 99.5))
    tool_x = 0.5 * (x_min + (x_max - 0.2))

    handle = top[top[:, 0] < tool_x + 0.14]
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        tool_y = 0.5 * (hy_min + hy_max)
    else:
        y_min = float(np.percentile(top[:, 1], 0.5))
        y_max = float(np.percentile(top[:, 1], 99.5))
        tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

    hook_pts = top[top[:, 0] >= tool_x + 0.155]
    if len(hook_pts) >= 10:
        hk_y_max = float(np.percentile(hook_pts[:, 1], 99.0))
        tool_y_hook = hk_y_max - 0.1
        if abs(tool_y_hook - tool_y) < 0.015:
            tool_y = 0.7 * tool_y + 0.3 * tool_y_hook

    if abs((x_max - x_min) - 0.2) > 0.018:
        hook_only = top[top[:, 1] > tool_y + 0.04]
        if len(hook_only) >= 10:
            hx_min = float(np.percentile(hook_only[:, 0], 1.0))
            hx_max = float(np.percentile(hook_only[:, 0], 99.0))
            if abs((hx_max - hx_min) - 0.05) < 0.015:
                tool_x = 0.5 * ((hx_min - 0.15) + (hx_max - 0.20))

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
        bpts = np.asarray(bpts, dtype=float)
        bpts = bpts[np.all(np.isfinite(bpts), axis=1)] if bpts.ndim == 2 and len(bpts) > 0 else bpts
        if bpts.ndim == 2 and len(bpts) >= 5:
            bz_top = float(np.percentile(bpts[:, 2], 95))
            btop = bpts[bpts[:, 2] >= bz_top - 0.01]
            if len(btop) < 3:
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
    grasp_z = tz
    chosen_lift_z = tz + 0.10
    grasp_ok = False

    robot.open()
    for dx in (0.025, 0.030, 0.040, 0.050, 0.020, 0.065):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.085, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (tz, tz + 0.004):
                    if robot.move([cand_x, grasp_y, gz], 0.0):
                        grasp_dx = dx
                        grasp_z = gz
                        chosen_lift_z = lz
                        grasp_ok = True
                        break
                if grasp_ok:
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if grasp_ok:
            break

    if not grasp_ok:
        cand_x = tx + grasp_dx
        robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)
        robot.move([cand_x, grasp_y, grasp_z], 0.0)

    robot.close()
    if not robot.move([tx + grasp_dx, grasp_y, chosen_lift_z], 0.0):
        for lz in (tz + 0.085, tz + 0.075, tz + 0.065):
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.006
    ctx['curr_pose'] = [tx + grasp_dx, grasp_y, chosen_lift_z, 0.0]


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        ctx['hook_ok'] = False
        return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    base_x = -0.615
    base_y = 0.0

    hook_dx_inner = ctx['hook_dx_inner']
    base_hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])
    curr = list(ctx.get('curr_pose', [float(ctx['tool_xyz'][0]) + ctx['grasp_dx'], float(ctx['tool_xyz'][1]), lift_z, 0.0]))

    def try_move(x, y, z, yaw):
        if robot.move([x, y, z], yaw):
            curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
            return True
        mx = 0.5 * (curr[0] + x)
        my = 0.5 * (curr[1] + y)
        mz = max(z, tz + 0.065)
        myaw = 0.5 * (curr[3] + yaw)
        if math.hypot(mx - curr[0], my - curr[1]) > 0.015 or abs(myaw - curr[3]) > 0.05:
            if robot.move([mx, my, mz], myaw):
                curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
        if math.hypot(x - curr[0], y - curr[1]) > 0.06 or abs(yaw - curr[3]) > 0.25:
            sx, sy, sz, syaw = curr[0], curr[1], curr[2], curr[3]
            ok = True
            for frac in (0.33, 0.67, 1.0):
                tx_i = sx + frac * (x - sx)
                ty_i = sy + frac * (y - sy)
                tz_i = max(z, tz + 0.065) if frac < 1.0 else z
                tyaw_i = syaw + frac * (yaw - syaw)
                if robot.move([tx_i, ty_i, tz_i], tyaw_i):
                    curr[0], curr[1], curr[2], curr[3] = tx_i, ty_i, tz_i, tyaw_i
                else:
                    ok = False
                    break
            if ok:
                return True
        return False

    def pose_for(dy_h, margin, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        phi = yaw - cube_yaw
        half_ext = 0.02 * (abs(math.cos(phi)) + abs(math.sin(phi)))
        target_hx = cx + (half_ext + margin) * c
        target_hy = cy + (half_ext + margin) * s
        off_x = hook_dx_inner * c - dy_h * s
        off_y = hook_dx_inner * s + dy_h * c
        return target_hx - off_x, target_hy - off_y

    theta_base = math.atan2(cy - base_y, cx - base_x)
    yaw_opt = theta_base - math.atan2(base_hook_dy, hook_dx_inner)

    candidates = []
    seen = []

    def add_cand(dy_h, margin, yaw):
        if yaw < -1.55 or yaw > 1.25:
            return
        px, py = pose_for(dy_h, margin, yaw)
        for spx, spy, syaw, sdy, sm in seen:
            if abs(px - spx) < 0.004 and abs(py - spy) < 0.004 and abs(yaw - syaw) < 0.04 and abs(dy_h - sdy) < 0.004 and abs(margin - sm) < 0.004:
                return
        seen.append((px, py, yaw, dy_h, margin))
        candidates.append((px, py, yaw, dy_h, margin))

    if abs(cy) < 0.28:
        for margin in (0.026, 0.018):
            add_cand(base_hook_dy, margin, 0.0)
        for margin in (0.024, 0.016):
            add_cand(base_hook_dy, margin, theta_base)
    else:
        for margin in (0.026, 0.018):
            add_cand(base_hook_dy, margin, theta_base)
        for margin in (0.024, 0.016):
            add_cand(base_hook_dy, margin, 0.0)

    yaw_raw = [
        yaw_opt,
        yaw_opt - 0.14,
        yaw_opt + 0.14,
        yaw_opt - 0.28,
        yaw_opt + 0.28,
        theta_base,
        -0.18,
        -0.35,
        -0.50,
        -0.68,
        -0.88,
        -1.08,
        0.15,
        0.35,
    ]
    angled = []
    for yaw in yaw_raw:
        if -1.55 <= yaw <= 1.25:
            px, py = pose_for(base_hook_dy, 0.016, yaw)
            dist = math.hypot(px - base_x, py - base_y)
            angled.append((dist, yaw))
    angled.sort(key=lambda item: item[0])

    for dist_val, yaw in angled:
        for margin in (0.024, 0.015):
            add_cand(base_hook_dy, margin, yaw)

    alt_dy = 0.072 if cy >= 0.0 else 0.053
    for margin in (0.022, 0.014):
        add_cand(alt_dy, margin, 0.0)
        add_cand(alt_dy, margin, theta_base)
        add_cand(alt_dy, margin, yaw_opt)

    for margin in (0.010, 0.006):
        add_cand(base_hook_dy, margin, 0.0)
        add_cand(base_hook_dy, margin, theta_base)
        for dist_val, yaw in angled[:5]:
            add_cand(base_hook_dy, margin, yaw)

    reach_dy = 0.076
    for margin in (0.016, 0.009):
        add_cand(reach_dy, margin, yaw_opt)
        for dist_val, yaw in angled[:3]:
            add_cand(reach_dy, margin, yaw)

    lz_list = []
    for lz in (lift_z, tz + 0.08, tz + 0.065):
        if all(abs(lz - prev) > 0.005 for prev in lz_list):
            lz_list.append(lz)
    dz_list = (tz + 0.006, tz + 0.012, tz + 0.018)

    chosen = None
    for px, py, yaw, dy_h, margin in candidates:
        ok_lift = False
        chosen_lz = lift_z
        for lz in lz_list:
            if try_move(px, py, lz, yaw):
                ok_lift = True
                chosen_lz = lz
                break
        if ok_lift:
            for dz in dz_list:
                if robot.move([px, py, dz], yaw):
                    curr[0], curr[1], curr[2], curr[3] = px, py, dz, yaw
                    chosen = (px, py, yaw, dy_h, margin, dz, chosen_lz)
                    break
            if chosen is not None:
                break

    if chosen is not None:
        ctx['hook_x'], ctx['hook_y'], ctx['hook_yaw'], ctx['hook_dy'], ctx['hook_margin'], ctx['down_z'], ctx['lift_z'] = chosen
        ctx['hook_ok'] = True
    else:
        px, py = pose_for(base_hook_dy, 0.015, 0.0)
        ctx['hook_x'] = px
        ctx['hook_y'] = py
        ctx['hook_yaw'] = 0.0
        ctx['hook_dy'] = base_hook_dy
        ctx['hook_margin'] = 0.015
        ctx['hook_ok'] = False

    ctx['curr_pose'] = curr


def pull(robot, ctx):
    if not ctx.get('hook_ok', True):
        return

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_yaw = ctx.get('hook_yaw', 0.0)
    hook_dy = ctx['hook_dy']
    hook_margin = ctx.get('hook_margin', 0.015)
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    down_z = ctx['down_z']
    lift_z = max(ctx['lift_z'], float(ctx['tool_xyz'][2]) + 0.065)
    tz = float(ctx['tool_xyz'][2])
    curr = list(ctx.get('curr_pose', [hook_x, hook_y, down_z, hook_yaw]))

    def try_move(x, y, z, yaw):
        if robot.move([x, y, z], yaw):
            curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
            return True
        mx = 0.5 * (curr[0] + x)
        my = 0.5 * (curr[1] + y)
        mz = max(z, tz + 0.065)
        myaw = 0.5 * (curr[3] + yaw)
        if math.hypot(mx - curr[0], my - curr[1]) > 0.015 or abs(myaw - curr[3]) > 0.05:
            if robot.move([mx, my, mz], myaw):
                curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
        return False

    def find_cube():
        res = robot.find_color('blue')
        if res is not None:
            return np.array(res[0], dtype=float), float(res[1])
        bpts = robot.color_points('blue')
        bpts = np.asarray(bpts, dtype=float)
        if bpts.ndim == 2 and len(bpts) > 0:
            bpts = bpts[np.all(np.isfinite(bpts), axis=1)]
            if len(bpts) >= 5:
                bz_top = float(np.percentile(bpts[:, 2], 95))
                btop = bpts[bpts[:, 2] >= bz_top - 0.01]
                if len(btop) < 3:
                    btop = bpts
                return np.array([
                    float(np.median(btop[:, 0])),
                    float(np.median(btop[:, 1])),
                    float(np.median(btop[:, 2]) - 0.02),
                ], dtype=float), cube_yaw
        return None, cube_yaw

    for attempt in range(4):
        c = math.cos(hook_yaw)
        s = math.sin(hook_yaw)
        pull_dx = -c
        pull_dy = -s

        phi = hook_yaw - cube_yaw
        half_ext = 0.02 * (abs(math.cos(phi)) + abs(math.sin(phi)))
        est_cx = hook_x + (hook_dx_inner * c - hook_dy * s) - (half_ext + hook_margin) * c
        est_cy = hook_y + (hook_dx_inner * s + hook_dy * c) - (half_ext + hook_margin) * s

        desired_dist = 0.42
        v0x = est_cx - base_x
        v0y = est_cy - base_y
        s_closest = max(0.0, -(v0x * pull_dx + v0y * pull_dy))
        perp_sq = max(0.0, (v0x * v0x + v0y * v0y) - s_closest * s_closest)
        perp = math.sqrt(perp_sq)
        if perp_sq < desired_dist * desired_dist:
            s_target = max(0.0, s_closest - math.sqrt(desired_dist * desired_dist - perp_sq)) + hook_margin
        else:
            s_target = s_closest + hook_margin

        if pull_dx < -0.1:
            max_s_x = max(0.0, (est_cx - (-0.35)) / (-pull_dx))
            s_target = min(s_target, max_s_x)
        if perp > 0.40 and attempt < 3:
            s_target = min(s_target, 0.24)
        s_target = min(s_target, 0.60)

        steps = max(1, int(math.ceil(s_target / 0.045)))
        curr_x, curr_y = hook_x, hook_y
        for i in range(1, steps + 1):
            dist = s_target * (i / float(steps))
            nx = hook_x + dist * pull_dx
            ny = hook_y + dist * pull_dy
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x, curr_y = nx, ny
                curr[0], curr[1], curr[2], curr[3] = nx, ny, down_z, hook_yaw
            else:
                mx = 0.5 * (curr_x + nx)
                my = 0.5 * (curr_y + ny)
                if math.hypot(mx - curr_x, my - curr_y) > 0.01 and robot.move([mx, my, down_z], hook_yaw):
                    curr_x, curr_y = mx, my
                    curr[0], curr[1], curr[2], curr[3] = mx, my, down_z, hook_yaw
                break

        lifted = False
        if robot.move([curr_x, curr_y, lift_z], hook_yaw):
            curr[0], curr[1], curr[2], curr[3] = curr_x, curr_y, lift_z, hook_yaw
            lifted = True
        else:
            for lz in (tz + 0.08, tz + 0.065):
                if robot.move([curr_x, curr_y, lz], hook_yaw):
                    curr[0], curr[1], curr[2], curr[3] = curr_x, curr_y, lz, hook_yaw
                    lift_z = lz
                    lifted = True
                    break
        if not lifted:
            if robot.move([curr_x + 0.05, curr_y, tz + 0.08], hook_yaw):
                curr_x += 0.05
                lift_z = tz + 0.08
                curr[0], curr[1], curr[2], curr[3] = curr_x, curr_y, lift_z, hook_yaw

        new_cube_xyz = None
        clear_offsets = (
            (0.0, -0.13),
            (0.08 * c, -0.11),
            (0.0, 0.14),
            (-0.10, -0.14),
            (0.10, 0.12),
        )
        for ox, oy in clear_offsets:
            if robot.move([curr_x + ox, curr_y + oy, lift_z], hook_yaw):
                curr[0], curr[1], curr[2], curr[3] = curr_x + ox, curr_y + oy, lift_z, hook_yaw
                new_cube_xyz, new_cube_yaw = find_cube()
                if new_cube_xyz is not None:
                    cube_yaw = new_cube_yaw
                    break
        if new_cube_xyz is None:
            new_cube_xyz, new_cube_yaw = find_cube()
            if new_cube_xyz is not None:
                cube_yaw = new_cube_yaw
        if new_cube_xyz is None:
            break

        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 3:
            break

        def rehook_pose(dy_h, margin, yaw):
            cc = math.cos(yaw)
            ss = math.sin(yaw)
            phi_r = yaw - cube_yaw
            he = 0.02 * (abs(math.cos(phi_r)) + abs(math.sin(phi_r)))
            thx = ncx + (he + margin) * cc
            thy = ncy + (he + margin) * ss
            return thx - (hook_dx_inner * cc - dy_h * ss), thy - (hook_dx_inner * ss + dy_h * cc)

        theta_base = math.atan2(ncy - base_y, ncx - base_x)
        yaw_opt = theta_base - math.atan2(0.0625, hook_dx_inner)
        rehook_cands = []
        yaw_order = [theta_base, 0.0, yaw_opt, -0.25, -0.45, -0.70, 0.20, 0.40]
        if abs(ncy) < 0.22:
            yaw_order = [0.0, theta_base, yaw_opt, -0.25, -0.45, -0.70, 0.20]
        for yaw in yaw_order:
            if -1.55 <= yaw <= 1.25:
                for margin in (0.025, 0.015, 0.008):
                    px, py = rehook_pose(0.0625, margin, yaw)
                    rehook_cands.append((px, py, yaw, 0.0625, margin))
        alt_dy = 0.072 if ncy >= 0.0 else 0.053
        for yaw in (theta_base, 0.0, yaw_opt):
            if -1.55 <= yaw <= 1.25:
                px, py = rehook_pose(alt_dy, 0.015, yaw)
                rehook_cands.append((px, py, yaw, alt_dy, 0.015))

        lz_list = []
        for lz in (lift_z, tz + 0.08, tz + 0.065):
            if all(abs(lz - prev) > 0.005 for prev in lz_list):
                lz_list.append(lz)

        found_rehook = False
        for px, py, yaw, dy_h, margin in rehook_cands:
            ok_lz = False
            for lz in lz_list:
                if try_move(px, py, lz, yaw):
                    lift_z = lz
                    ok_lz = True
                    break
            if ok_lz:
                for dz in (tz + 0.006, tz + 0.012, tz + 0.018):
                    if robot.move([px, py, dz], yaw):
                        hook_x, hook_y, hook_yaw, hook_dy, hook_margin, down_z = px, py, yaw, dy_h, margin, dz
                        curr[0], curr[1], curr[2], curr[3] = px, py, dz, yaw
                        found_rehook = True
                        break
                if found_rehook:
                    break
        if not found_rehook:
            break

    ctx['curr_pose'] = curr