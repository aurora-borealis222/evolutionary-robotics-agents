def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]

    z_top = float(np.percentile(pts[:, 2], 98))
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

    hook_block = top[top[:, 1] >= tool_y + 0.04]
    if len(hook_block) >= 10:
        hk_x_min = float(np.percentile(hook_block[:, 0], 1.0))
        hk_x_max = float(np.percentile(hook_block[:, 0], 99.0))
        tool_x_hook = 0.5 * ((hk_x_min - 0.15) + (hk_x_max - 0.20))
        if abs(tool_x_hook - tool_x) < 0.015:
            tool_x = 0.7 * tool_x + 0.3 * tool_x_hook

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
        bvalid = np.all(np.isfinite(bpts), axis=1)
        bpts = bpts[bvalid]
        if len(bpts) > 0:
            ctx['cube_xyz'] = np.array([
                float(np.median(bpts[:, 0])),
                float(np.median(bpts[:, 1])),
                0.02,
            ], dtype=float)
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
    for dx in (0.025, 0.03, 0.04, 0.05, 0.06):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.085, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                    grasp_dx = dx
                    chosen_lift_z = lz
                    grasp_ok = True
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
        for lz in (tz + 0.085, tz + 0.075, tz + 0.065, tz + 0.11):
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008
    ctx['curr_pose'] = [tx + grasp_dx, grasp_y, chosen_lift_z, 0.0]


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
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
        mz = max(z, tz + 0.075)
        myaw = 0.5 * (curr[3] + yaw)
        if math.hypot(mx - curr[0], my - curr[1]) > 0.015 or abs(myaw - curr[3]) > 0.05:
            if robot.move([mx, my, mz], myaw):
                curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
        if abs(yaw - curr[3]) > 0.25:
            if robot.move([curr[0], curr[1], mz], yaw):
                curr[2], curr[3] = mz, yaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
            if robot.move([x, y, mz], curr[3]):
                curr[0], curr[1], curr[2] = x, y, mz
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
        return False

    def pose_for(dy_h, margin, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        half_ext = 0.02 * (abs(c) + abs(s))
        target_hx = cx + (half_ext + margin) * c
        target_hy = cy + (half_ext + margin) * s
        off_x = hook_dx_inner * c - dy_h * s
        off_y = hook_dx_inner * s + dy_h * c
        return target_hx - off_x, target_hy - off_y

    def score_yaw(yaw, dy_h, margin):
        c = math.cos(yaw)
        s = math.sin(yaw)
        pull_dx = -c
        pull_dy = -s
        v0x = cx - base_x
        v0y = cy - base_y
        s_closest = -(v0x * pull_dx + v0y * pull_dy)
        if s_closest <= 0.05:
            return None
        s_max = 0.60
        if pull_dx < -0.1:
            s_max = min(s_max, max(0.0, (cx - (-0.35)) / (-pull_dx)))
        s_eff = max(0.0, min(s_closest, s_max))
        if s_eff <= 0.05:
            return None
        d_best = math.hypot(v0x + s_eff * pull_dx, v0y + s_eff * pull_dy)
        px, py = pose_for(dy_h, margin, yaw)
        dist_tcp = math.hypot(px - base_x, py - base_y)
        if d_best < 0.48:
            tier = 0
            key = (tier, 0 if abs(yaw) < 1e-3 else 1, dist_tcp)
        elif d_best < 0.57:
            tier = 1
            key = (tier, d_best, dist_tcp)
        else:
            tier = 2
            key = (tier, d_best, dist_tcp)
        return (key, px, py, yaw, dy_h, margin)

    theta_base = math.atan2(cy - base_y, cx - base_x)
    eff_dx = max(0.04, hook_dx_inner - 0.042)
    yaw_reach = theta_base - math.atan2(base_hook_dy, eff_dx)
    raw_yaws = [0.0, theta_base, yaw_reach]
    for k in range(-10, 11):
        raw_yaws.append(k * 0.14)

    yaw_pool = []
    for yv in raw_yaws:
        if yv < -1.45 or yv > 1.45:
            continue
        if all(abs(yv - prev) > 0.04 for prev in yaw_pool):
            yaw_pool.append(yv)

    primary = []
    for yv in yaw_pool:
        info = score_yaw(yv, base_hook_dy, 0.022)
        if info is not None:
            primary.append(info)
    primary.sort(key=lambda item: item[0])

    candidates = []
    for item in primary:
        candidates.append((item[1], item[2], item[3], item[4], item[5]))

    top_yaws = [item[3] for item in primary[:8]]
    for margin in (0.014, 0.028, 0.008):
        for yv in top_yaws:
            px, py = pose_for(base_hook_dy, margin, yv)
            candidates.append((px, py, yv, base_hook_dy, margin))

    alt_dys = (0.054, 0.070) if cy >= 0.0 else (0.070, 0.054)
    for dy_h in alt_dys:
        for yv in top_yaws[:5]:
            px, py = pose_for(dy_h, 0.016, yv)
            candidates.append((px, py, yv, dy_h, 0.016))

    lz_list = []
    for lz in (lift_z, tz + 0.08, tz + 0.065, tz + 0.11):
        if all(abs(lz - prev) > 0.005 for prev in lz_list):
            lz_list.append(lz)
    dz_list = (tz + 0.008, tz + 0.015, tz + 0.020)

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
        px, py = pose_for(base_hook_dy, 0.018, 0.0)
        ctx['hook_x'] = px
        ctx['hook_y'] = py
        ctx['hook_yaw'] = 0.0
        ctx['hook_dy'] = base_hook_dy
        ctx['hook_margin'] = 0.018
        ctx['hook_ok'] = False

    ctx['curr_pose'] = curr


def pull(robot, ctx):
    if not ctx.get('hook_ok', True):
        return

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    base_hook_dy = 0.0625
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_yaw = ctx.get('hook_yaw', 0.0)
    hook_dy = ctx['hook_dy']
    hook_margin = ctx.get('hook_margin', 0.018)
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
        mz = max(z, tz + 0.075)
        myaw = 0.5 * (curr[3] + yaw)
        if math.hypot(mx - curr[0], my - curr[1]) > 0.015 or abs(myaw - curr[3]) > 0.05:
            if robot.move([mx, my, mz], myaw):
                curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
        if abs(yaw - curr[3]) > 0.25:
            if robot.move([curr[0], curr[1], mz], yaw):
                curr[2], curr[3] = mz, yaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
            if robot.move([x, y, mz], curr[3]):
                curr[0], curr[1], curr[2] = x, y, mz
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
        return False

    for attempt in range(5):
        c = math.cos(hook_yaw)
        s = math.sin(hook_yaw)
        pull_dx = -c
        pull_dy = -s

        half_ext = 0.02 * (abs(c) + abs(s))
        est_cx = hook_x + (hook_dx_inner * c - hook_dy * s) - (half_ext + hook_margin) * c
        est_cy = hook_y + (hook_dx_inner * s + hook_dy * c) - (half_ext + hook_margin) * s

        desired_dist = 0.40
        v0x = est_cx - base_x
        v0y = est_cy - base_y
        s_closest = max(0.0, -(v0x * pull_dx + v0y * pull_dy))
        perp_sq = max(0.0, (v0x * v0x + v0y * v0y) - s_closest * s_closest)
        d_perp = math.sqrt(perp_sq)

        if d_perp <= 0.48:
            if perp_sq < desired_dist * desired_dist:
                s_target = max(0.0, s_closest - math.sqrt(desired_dist * desired_dist - perp_sq))
            else:
                s_target = s_closest
        else:
            s_target = min(s_closest, 0.28)

        if pull_dx < -0.1:
            max_s_x = max(0.0, (est_cx - (-0.35)) / (-pull_dx))
            s_target = min(s_target, max_s_x)
        s_target = min(s_target, 0.60)

        steps = max(1, int(math.ceil(s_target / 0.05)))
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

        if robot.move([curr_x, curr_y, lift_z], hook_yaw):
            curr[0], curr[1], curr[2], curr[3] = curr_x, curr_y, lift_z, hook_yaw
        else:
            for lz in (tz + 0.08, tz + 0.065, tz + 0.11):
                if robot.move([curr_x, curr_y, lz], hook_yaw):
                    curr[0], curr[1], curr[2], curr[3] = curr_x, curr_y, lz, hook_yaw
                    lift_z = lz
                    break

        clear_offsets = (
            (0.12 * s, -0.12 * c),
            (-0.12 * c, -0.12 * s),
            (0.0, -0.12),
            (0.0, 0.12),
        )
        res = None
        for ox, oy in clear_offsets:
            if robot.move([curr_x + ox, curr_y + oy, lift_z], hook_yaw):
                curr[0], curr[1], curr[2], curr[3] = curr_x + ox, curr_y + oy, lift_z, hook_yaw
                res = robot.find_color('blue')
                if res is not None:
                    break
        if res is None:
            res = robot.find_color('blue')
        if res is None:
            break

        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 4:
            break

        def rehook_pose(dy_h, margin, yaw):
            cc = math.cos(yaw)
            ss = math.sin(yaw)
            he = 0.02 * (abs(cc) + abs(ss))
            thx = ncx + (he + margin) * cc
            thy = ncy + (he + margin) * ss
            return thx - (hook_dx_inner * cc - dy_h * ss), thy - (hook_dx_inner * ss + dy_h * cc)

        def score_rehook(yaw, dy_h, margin):
            cc = math.cos(yaw)
            ss = math.sin(yaw)
            pdx = -cc
            pdy = -ss
            vx = ncx - base_x
            vy = ncy - base_y
            sc = -(vx * pdx + vy * pdy)
            if sc <= 0.05:
                return None
            sm = 0.60
            if pdx < -0.1:
                sm = min(sm, max(0.0, (ncx - (-0.35)) / (-pdx)))
            se = max(0.0, min(sc, sm))
            if se <= 0.05:
                return None
            db = math.hypot(vx + se * pdx, vy + se * pdy)
            px, py = rehook_pose(dy_h, margin, yaw)
            dt = math.hypot(px - base_x, py - base_y)
            if db < 0.48:
                key = (0, 0 if abs(yaw) < 1e-3 else 1, dt)
            elif db < 0.57:
                key = (1, db, dt)
            else:
                key = (2, db, dt)
            return (key, px, py, yaw, dy_h, margin)

        theta_base = math.atan2(ncy - base_y, ncx - base_x)
        eff_dx = max(0.04, hook_dx_inner - 0.042)
        yaw_reach = theta_base - math.atan2(base_hook_dy, eff_dx)
        raw_yaws = [0.0, theta_base, yaw_reach]
        for k in range(-10, 11):
            raw_yaws.append(k * 0.14)

        yaw_pool = []
        for yv in raw_yaws:
            if yv < -1.45 or yv > 1.45:
                continue
            if all(abs(yv - prev) > 0.04 for prev in yaw_pool):
                yaw_pool.append(yv)

        scored = []
        for yv in yaw_pool:
            info = score_rehook(yv, base_hook_dy, 0.022)
            if info is not None:
                scored.append(info)
        scored.sort(key=lambda item: item[0])

        rehook_cands = [(item[1], item[2], item[3], item[4], item[5]) for item in scored]
        top_yaws = [item[3] for item in scored[:6]]
        for margin in (0.014, 0.008):
            for yv in top_yaws:
                px, py = rehook_pose(base_hook_dy, margin, yv)
                rehook_cands.append((px, py, yv, base_hook_dy, margin))

        found_rehook = False
        for px, py, yaw, dy_h, margin in rehook_cands:
            if try_move(px, py, lift_z, yaw):
                for dz in (tz + 0.008, tz + 0.015, tz + 0.020):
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