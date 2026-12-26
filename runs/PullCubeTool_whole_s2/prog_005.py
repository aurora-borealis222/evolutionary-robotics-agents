def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
        valid = np.all(np.isfinite(pts[:, :3]), axis=1)
        pts = pts[valid, :3]
    else:
        pts = np.zeros((0, 3), dtype=float)

    if len(pts) < 10:
        tool_res = robot.find_color('red')
        if tool_res is not None:
            ctx['tool_xyz'] = np.array(tool_res[0], dtype=float)
        else:
            ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
    else:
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

        hook_side = top[top[:, 1] > tool_y + 0.04]
        if len(hook_side) >= 15:
            hx_min = float(np.percentile(hook_side[:, 0], 1.0))
            hx_max = float(np.percentile(hook_side[:, 0], 99.0))
            if 0.035 <= (hx_max - hx_min) <= 0.065:
                tool_x_hook = 0.5 * ((hx_min - 0.15) + (hx_max - 0.20))
                if abs(tool_x_hook - tool_x) < 0.015:
                    tool_x = 0.75 * tool_x + 0.25 * tool_x_hook

        tool_z = float(np.median(top[:, 2]) - 0.025)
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

    grasp_dx = 0.025
    grasp_y = ty
    grasp_z = tz
    chosen_lift_z = tz + 0.10
    grasp_ok = False

    robot.open()
    for dx in (0.025, 0.03, 0.035, 0.04, 0.05, 0.06):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.085, tz + 0.12, tz + 0.14):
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
    lifted = False
    for lz in (chosen_lift_z, tz + 0.10, tz + 0.085, tz + 0.075, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            chosen_lift_z = lz
            lifted = True
            break
    if not lifted:
        robot.move([tx + grasp_dx, grasp_y, chosen_lift_z], 0.0)

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008
    ctx['curr_pose'] = [tx + grasp_dx, grasp_y, chosen_lift_z, 0.0]


def hook(robot, ctx):
    if ctx.get('cube_xyz') is None:
        cube_res = robot.find_color('blue')
        if cube_res is not None:
            ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
            ctx['cube_yaw'] = float(cube_res[1])
        else:
            ctx['hook_ok'] = False
            return

    cube_xyz = ctx['cube_xyz']
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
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
        sx, sy, sz, syaw = curr[0], curr[1], curr[2], curr[3]
        mz = max(z, tz + 0.065)
        dist_xy = math.hypot(x - sx, y - sy)
        dyaw = abs(yaw - syaw)
        if dist_xy > 0.02 or dyaw > 0.05:
            mx = 0.5 * (sx + x)
            my = 0.5 * (sy + y)
            myaw = 0.5 * (syaw + yaw)
            if robot.move([mx, my, mz], myaw):
                curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
            if dist_xy > 0.20 or dyaw > 0.30:
                if robot.move([curr[0], curr[1], mz], yaw):
                    curr[2], curr[3] = mz, yaw
                    if robot.move([x, y, z], yaw):
                        curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                        return True
                sx2, sy2, syaw2 = curr[0], curr[1], curr[3]
                ok_chain = True
                for k in (1, 2, 3):
                    frac = k / 3.0
                    wx = sx2 + (x - sx2) * frac
                    wy = sy2 + (y - sy2) * frac
                    wyaw = syaw2 + (yaw - syaw2) * frac
                    wz = mz if k < 3 else z
                    if robot.move([wx, wy, wz], wyaw):
                        curr[0], curr[1], curr[2], curr[3] = wx, wy, wz, wyaw
                    else:
                        ok_chain = False
                        break
                if ok_chain:
                    return True
        return False

    def cube_half_ext(yaw):
        return 0.02 * (abs(math.cos(yaw - cube_yaw)) + abs(math.sin(yaw - cube_yaw)))

    def pose_for(dy_h, margin, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        half_ext = cube_half_ext(yaw)
        target_hx = cx + (half_ext + margin) * c
        target_hy = cy + (half_ext + margin) * s
        off_x = hook_dx_inner * c - dy_h * s
        off_y = hook_dx_inner * s + dy_h * c
        return target_hx - off_x, target_hy - off_y

    theta_base = math.atan2(cy - base_y, cx - base_x)

    def make_angled_yaws(dy_h, margin):
        eff_dx = max(0.03, hook_dx_inner - (0.02 + margin))
        yaw_reach = theta_base - math.atan2(dy_h, eff_dx)
        yaw_reach_raw = theta_base - math.atan2(dy_h, hook_dx_inner)
        raw_list = [
            yaw_reach,
            yaw_reach_raw,
            theta_base,
            yaw_reach - 0.15,
            yaw_reach + 0.15,
            -0.20, -0.35, -0.50, -0.70, -0.90,
            0.15, 0.30, 0.45, 0.65,
        ]
        dedup = []
        for yv in raw_list:
            if yv < -1.25 or yv > 0.90:
                continue
            if all(abs(yv - prev) > 0.06 for prev in dedup):
                dedup.append(yv)
        scored = []
        for yv in dedup:
            px, py = pose_for(dy_h, margin, yv)
            dist = math.hypot(px - base_x, py - base_y)
            scored.append((dist, yv))
        scored.sort(key=lambda item: item[0])
        return [yv for dist, yv in scored]

    candidates = []
    alt_dy = 0.068 if cy < 0.0 else 0.056

    safe_zero = []
    for margin in (0.025, 0.018):
        px, py = pose_for(base_hook_dy, margin, 0.0)
        safe_zero.append((px, py, 0.0, base_hook_dy, margin))

    safe_angled = []
    for margin in (0.025, 0.018):
        for yaw in make_angled_yaws(base_hook_dy, margin)[:7]:
            px, py = pose_for(base_hook_dy, margin, yaw)
            safe_angled.append((px, py, yaw, base_hook_dy, margin))

    if abs(cy) <= 0.45:
        candidates.extend(safe_zero)
        candidates.extend(safe_angled)
    else:
        candidates.extend(safe_angled)
        candidates.extend(safe_zero)

    for margin in (0.020, 0.012):
        px, py = pose_for(alt_dy, margin, 0.0)
        candidates.append((px, py, 0.0, alt_dy, margin))
        for yaw in make_angled_yaws(alt_dy, margin)[:5]:
            px, py = pose_for(alt_dy, margin, yaw)
            candidates.append((px, py, yaw, alt_dy, margin))

    for margin in (0.012, 0.008):
        px, py = pose_for(base_hook_dy, margin, 0.0)
        candidates.append((px, py, 0.0, base_hook_dy, margin))
        for yaw in make_angled_yaws(base_hook_dy, margin)[:5]:
            px, py = pose_for(base_hook_dy, margin, yaw)
            candidates.append((px, py, yaw, base_hook_dy, margin))

    lz_list = []
    for lz in (lift_z, tz + 0.08, tz + 0.11, tz + 0.065):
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
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_yaw = ctx.get('hook_yaw', 0.0)
    hook_dy = ctx['hook_dy']
    hook_margin = ctx.get('hook_margin', 0.018)
    down_z = ctx['down_z']
    lift_z = max(ctx['lift_z'], float(ctx['tool_xyz'][2]) + 0.065)
    tz = float(ctx['tool_xyz'][2])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    curr = list(ctx.get('curr_pose', [hook_x, hook_y, down_z, hook_yaw]))

    prev_dist = None
    if ctx.get('cube_xyz') is not None:
        prev_dist = math.hypot(float(ctx['cube_xyz'][0]) - base_x, float(ctx['cube_xyz'][1]) - base_y)

    def try_move(x, y, z, yaw):
        if robot.move([x, y, z], yaw):
            curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
            return True
        sx, sy, sz, syaw = curr[0], curr[1], curr[2], curr[3]
        mz = max(z, tz + 0.065)
        dist_xy = math.hypot(x - sx, y - sy)
        dyaw = abs(yaw - syaw)
        if dist_xy > 0.02 or dyaw > 0.05:
            mx = 0.5 * (sx + x)
            my = 0.5 * (sy + y)
            myaw = 0.5 * (syaw + yaw)
            if robot.move([mx, my, mz], myaw):
                curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
            if dist_xy > 0.20 or dyaw > 0.30:
                if robot.move([curr[0], curr[1], mz], yaw):
                    curr[2], curr[3] = mz, yaw
                    if robot.move([x, y, z], yaw):
                        curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                        return True
        return False

    def cube_half_ext(yaw, c_yaw):
        return 0.02 * (abs(math.cos(yaw - c_yaw)) + abs(math.sin(yaw - c_yaw)))

    for attempt in range(4):
        c = math.cos(hook_yaw)
        s = math.sin(hook_yaw)
        pull_dx = -c
        pull_dy = -s

        half_ext = cube_half_ext(hook_yaw, cube_yaw)
        est_cx = hook_x + (hook_dx_inner * c - hook_dy * s) - (half_ext + hook_margin) * c
        est_cy = hook_y + (hook_dx_inner * s + hook_dy * c) - (half_ext + hook_margin) * s

        desired_dist = 0.42
        v0x = est_cx - base_x
        v0y = est_cy - base_y
        s_closest = max(0.0, -(v0x * pull_dx + v0y * pull_dy))
        perp_sq = (v0x * v0x + v0y * v0y) - s_closest * s_closest
        if perp_sq < desired_dist * desired_dist:
            s_target = max(0.0, s_closest - math.sqrt(desired_dist * desired_dist - perp_sq))
        else:
            s_target = s_closest

        if pull_dx < -0.1:
            max_s_x = max(0.0, (est_cx - (-0.35)) / (-pull_dx))
            s_target = min(s_target, max_s_x)
        s_target = min(s_target, 0.65)

        steps = max(1, int(math.ceil(s_target / 0.04)))
        curr_x, curr_y = hook_x, hook_y
        for i in range(1, steps + 1):
            dist = s_target * (i / float(steps))
            nx = hook_x + dist * pull_dx
            ny = hook_y + dist * pull_dy
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x, curr_y = nx, ny
                curr[0], curr[1], curr[2], curr[3] = nx, ny, down_z, hook_yaw
            else:
                moved_partial = False
                for frac in (0.5, 0.25):
                    px = curr_x + frac * (nx - curr_x)
                    py = curr_y + frac * (ny - curr_y)
                    if math.hypot(px - curr_x, py - curr_y) > 0.008:
                        if robot.move([px, py, down_z], hook_yaw):
                            curr_x, curr_y = px, py
                            curr[0], curr[1], curr[2], curr[3] = px, py, down_z, hook_yaw
                            moved_partial = True
                            break
                if not moved_partial:
                    break
                break

        if robot.move([curr_x, curr_y, lift_z], hook_yaw):
            curr[0], curr[1], curr[2], curr[3] = curr_x, curr_y, lift_z, hook_yaw
        else:
            for lz in (tz + 0.09, tz + 0.08, tz + 0.065):
                if robot.move([curr_x, curr_y, lz], hook_yaw):
                    curr[0], curr[1], curr[2], curr[3] = curr_x, curr_y, lz, hook_yaw
                    lift_z = lz
                    break

        clear_offsets = (
            (0.0, -0.14),
            (0.08 * c, -0.12),
            (-0.08, -0.14),
            (0.0, 0.14),
            (0.12, -0.16),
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
        cube_yaw = float(res[1])
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 3:
            break

        small_progress = (prev_dist is not None and (prev_dist - dist_from_base) < 0.04)
        prefer_angled = (abs(hook_yaw) < 0.12) or (abs(ncy) > 0.42) or small_progress
        prev_dist = dist_from_base

        def rehook_pose(dy_h, margin, yaw):
            cc = math.cos(yaw)
            ss = math.sin(yaw)
            he = cube_half_ext(yaw, cube_yaw)
            thx = ncx + (he + margin) * cc
            thy = ncy + (he + margin) * ss
            return thx - (hook_dx_inner * cc - dy_h * ss), thy - (hook_dx_inner * ss + dy_h * cc)

        theta_base = math.atan2(ncy - base_y, ncx - base_x)
        eff_dx = max(0.03, hook_dx_inner - 0.04)
        yaw_reach = theta_base - math.atan2(0.0625, eff_dx)
        yaw_pool = [
            yaw_reach,
            theta_base,
            theta_base - math.atan2(0.0625, hook_dx_inner),
            -0.25, -0.45, -0.65, -0.85,
            0.20, 0.40, 0.60,
        ]
        angled_yaws = []
        for yv in yaw_pool:
            if -1.25 <= yv <= 0.90:
                if all(abs(yv - prev) > 0.07 for prev in angled_yaws):
                    if not (small_progress and abs(yv - hook_yaw) < 0.10):
                        angled_yaws.append(yv)

        angled_scored = []
        for yv in angled_yaws:
            px, py = rehook_pose(0.0625, 0.018, yv)
            angled_scored.append((math.hypot(px - base_x, py - base_y), yv))
        angled_scored.sort(key=lambda item: item[0])

        zero_cands = []
        if not (small_progress and abs(hook_yaw) < 0.10):
            for margin in (0.025, 0.016, 0.009):
                px, py = rehook_pose(0.0625, margin, 0.0)
                zero_cands.append((px, py, 0.0, 0.0625, margin))

        angled_cands = []
        for dist_val, yaw in angled_scored[:6]:
            for margin in (0.022, 0.014):
                px, py = rehook_pose(0.0625, margin, yaw)
                angled_cands.append((px, py, yaw, 0.0625, margin))

        rehook_cands = (angled_cands + zero_cands) if prefer_angled else (zero_cands + angled_cands)

        found_rehook = False
        lz_tries = [lift_z]
        for alt_lz in (tz + 0.10, tz + 0.08, tz + 0.065):
            if all(abs(alt_lz - prev) > 0.005 for prev in lz_tries):
                lz_tries.append(alt_lz)

        for px, py, yaw, dy_h, margin in rehook_cands:
            ok_lz = False
            for alt_lz in lz_tries:
                if try_move(px, py, alt_lz, yaw):
                    lift_z = alt_lz
                    ok_lz = True
                    break
            if ok_lz:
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