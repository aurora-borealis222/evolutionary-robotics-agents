def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]

    z_top = float(np.percentile(pts[:, 2], 98))
    top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 10:
        top = pts[pts[:, 2] >= z_top - 0.025]
    if len(top) < 10:
        top = pts

    if len(top) >= 50:
        x_min = float(np.percentile(top[:, 0], 1.0))
        x_max = float(np.percentile(top[:, 0], 99.0))
    else:
        x_min = float(np.percentile(top[:, 0], 0.5))
        x_max = float(np.percentile(top[:, 0], 99.5))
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

    hook_pts = top[top[:, 0] >= tool_x + 0.155]
    if len(hook_pts) >= 10:
        hk_y_max = float(np.percentile(hook_pts[:, 1], 99.0))
        tool_y_hook = hk_y_max - 0.1
        if abs(tool_y_hook - tool_y) < 0.015:
            tool_y = 0.7 * tool_y + 0.3 * tool_y_hook

    hk_side = top[top[:, 1] > tool_y + 0.045]
    if len(hk_side) >= 10:
        hs_x_min = float(np.percentile(hk_side[:, 0], 1.5))
        hs_x_max = float(np.percentile(hk_side[:, 0], 98.5))
        tx_from_hk = 0.5 * ((hs_x_min - 0.15) + (hs_x_max - 0.20))
        if abs(tx_from_hk - tool_x) < 0.015:
            tool_x = 0.75 * tool_x + 0.25 * tx_from_hk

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

    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is not None:
        cube_dist = math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y)
    else:
        cube_dist = 0.90

    if cube_dist > 0.88:
        dx_order = (0.025, 0.030, 0.035, 0.045)
    else:
        dx_order = (0.032, 0.025, 0.040, 0.050)

    grasp_dx = dx_order[0]
    grasp_y = ty
    grasp_z = tz
    chosen_lift_z = tz + 0.10
    grasp_ok = False

    robot.open()
    for dx in dx_order:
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
    ctx['down_z'] = tz + 0.008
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
        dist_xy = math.hypot(x - curr[0], y - curr[1])
        dyaw = abs(yaw - curr[3])
        mz = max(z, tz + 0.065)
        if dist_xy > 0.015 or dyaw > 0.05:
            mx = 0.5 * (curr[0] + x)
            my = 0.5 * (curr[1] + y)
            myaw = 0.5 * (curr[3] + yaw)
            if robot.move([mx, my, mz], myaw):
                curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
        if dist_xy > 0.06 or dyaw > 0.25:
            p0x, p0y, p0yaw = curr[0], curr[1], curr[3]
            if robot.move([p0x + (x - p0x) / 3.0, p0y + (y - p0y) / 3.0, mz], p0yaw + (yaw - p0yaw) / 3.0):
                curr[0], curr[1], curr[2], curr[3] = p0x + (x - p0x) / 3.0, p0y + (y - p0y) / 3.0, mz, p0yaw + (yaw - p0yaw) / 3.0
                if robot.move([p0x + 2.0 * (x - p0x) / 3.0, p0y + 2.0 * (y - p0y) / 3.0, mz], p0yaw + 2.0 * (yaw - p0yaw) / 3.0):
                    curr[0], curr[1], curr[2], curr[3] = p0x + 2.0 * (x - p0x) / 3.0, p0y + 2.0 * (y - p0y) / 3.0, mz, p0yaw + 2.0 * (yaw - p0yaw) / 3.0
                    if robot.move([x, y, z], yaw):
                        curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                        return True
        return False

    def cube_half_ext(yaw):
        rel = cube_yaw - yaw
        return 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))

    def clamp_dy(dy_h, yaw):
        he = cube_half_ext(yaw)
        dy_min = 0.025 + he + 0.004
        dy_max = 0.100 - he + 0.005
        if dy_min > dy_max:
            return 0.5 * (dy_min + dy_max)
        return max(dy_min, min(dy_max, dy_h))

    def pose_for(dy_h, margin, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        he = cube_half_ext(yaw)
        target_hx = cx + (he + margin) * c
        target_hy = cy + (he + margin) * s
        off_x = hook_dx_inner * c - dy_h * s
        off_y = hook_dx_inner * s + dy_h * c
        return target_hx - off_x, target_hy - off_y

    dy_center = clamp_dy(base_hook_dy, 0.0)
    alt_dy_raw = 0.076 if cy >= 0.0 else 0.050
    alt_dy = clamp_dy(alt_dy_raw, 0.0)

    candidates = []
    for margin in (0.028, 0.020, 0.014):
        px, py = pose_for(dy_center, margin, 0.0)
        candidates.append((px, py, 0.0, dy_center, margin))

    if abs(alt_dy - dy_center) > 0.003:
        for margin in (0.024, 0.016):
            px, py = pose_for(alt_dy, margin, 0.0)
            candidates.append((px, py, 0.0, alt_dy, margin))

    theta_base = math.atan2(cy - base_y, cx - base_x)
    yaw_opt = theta_base - math.atan2(base_hook_dy, hook_dx_inner)
    yaw_opt_alt = theta_base - math.atan2(alt_dy_raw, hook_dx_inner)
    yaw_pool = [yaw_opt, yaw_opt_alt, -0.18, -0.32, -0.45, -0.60, -0.75, -0.90, 0.12, 0.25]
    unique_yaws = []
    for yaw in yaw_pool:
        if -1.05 <= yaw <= 0.55:
            if all(abs(yaw - prev) > 0.06 for prev in unique_yaws):
                unique_yaws.append(yaw)

    angled = []
    for yaw in unique_yaws:
        dy_c = clamp_dy(base_hook_dy, yaw)
        px, py = pose_for(dy_c, 0.018, yaw)
        dist = math.hypot(px - base_x, py - base_y)
        angled.append((dist, yaw, dy_c))
    angled.sort(key=lambda item: item[0])

    for _, yaw, dy_c in angled:
        for margin in (0.024, 0.016):
            px, py = pose_for(dy_c, margin, yaw)
            candidates.append((px, py, yaw, dy_c, margin))

    for margin in (0.010, 0.006):
        px, py = pose_for(dy_center, margin, 0.0)
        candidates.append((px, py, 0.0, dy_center, margin))
        if abs(alt_dy - dy_center) > 0.003:
            px, py = pose_for(alt_dy, margin, 0.0)
            candidates.append((px, py, 0.0, alt_dy, margin))

    for _, yaw, dy_c in angled[:4]:
        for margin in (0.010, 0.005):
            px, py = pose_for(dy_c, margin, yaw)
            candidates.append((px, py, yaw, dy_c, margin))

    if angled:
        _, best_yaw, best_dy = angled[0]
        alt_ang_dy = clamp_dy(alt_dy_raw, best_yaw)
        if abs(alt_ang_dy - best_dy) > 0.003:
            for margin in (0.016, 0.008):
                px, py = pose_for(alt_ang_dy, margin, best_yaw)
                candidates.append((px, py, best_yaw, alt_ang_dy, margin))

    lz_list = []
    for lz in (lift_z, tz + 0.08, tz + 0.065):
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
        px, py = pose_for(dy_center, 0.015, 0.0)
        ctx['hook_x'] = px
        ctx['hook_y'] = py
        ctx['hook_yaw'] = 0.0
        ctx['hook_dy'] = dy_center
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
        dist_xy = math.hypot(x - curr[0], y - curr[1])
        dyaw = abs(yaw - curr[3])
        mz = max(z, tz + 0.065)
        if dist_xy > 0.015 or dyaw > 0.05:
            mx = 0.5 * (curr[0] + x)
            my = 0.5 * (curr[1] + y)
            myaw = 0.5 * (curr[3] + yaw)
            if robot.move([mx, my, mz], myaw):
                curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                if robot.move([x, y, z], yaw):
                    curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                    return True
        return False

    def cube_half_ext(yaw, cyaw):
        rel = cyaw - yaw
        return 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))

    def clamp_dy(dy_h, yaw, cyaw):
        he = cube_half_ext(yaw, cyaw)
        dy_min = 0.025 + he + 0.004
        dy_max = 0.100 - he + 0.005
        if dy_min > dy_max:
            return 0.5 * (dy_min + dy_max)
        return max(dy_min, min(dy_max, dy_h))

    for attempt in range(4):
        c = math.cos(hook_yaw)
        s = math.sin(hook_yaw)
        pull_dx = -c
        pull_dy = -s

        he = cube_half_ext(hook_yaw, cube_yaw)
        est_cx = hook_x + (hook_dx_inner * c - hook_dy * s) - (he + hook_margin) * c
        est_cy = hook_y + (hook_dx_inner * s + hook_dy * c) - (he + hook_margin) * s

        desired_dist = 0.45
        v0x = est_cx - base_x
        v0y = est_cy - base_y
        s_closest = max(0.0, -(v0x * pull_dx + v0y * pull_dy))
        perp_sq = (v0x * v0x + v0y * v0y) - s_closest * s_closest
        if perp_sq < desired_dist * desired_dist:
            s_target = max(0.0, s_closest - math.sqrt(desired_dist * desired_dist - perp_sq))
        else:
            s_target = s_closest

        if pull_dx < -0.1:
            max_s_x = max(0.0, (est_cx - (-0.30)) / (-pull_dx))
            s_target = min(s_target, max_s_x)
        s_target = min(s_target, 0.65)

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
            for lz in (tz + 0.08, tz + 0.065):
                if robot.move([curr_x, curr_y, lz], hook_yaw):
                    curr[0], curr[1], curr[2], curr[3] = curr_x, curr_y, lz, hook_yaw
                    lift_z = lz
                    break

        if curr_y >= 0.0:
            clear_dirs = ((0.0, -0.12), (0.10 * s, -0.10 * c), (0.08 * c, -0.10), (0.0, 0.12))
        else:
            clear_dirs = ((0.0, 0.12), (-0.10 * s, 0.10 * c), (0.0, -0.12), (0.08 * c, 0.10))

        cleared = False
        for ox, oy in clear_dirs:
            if robot.move([curr_x + ox, curr_y + oy, lift_z], hook_yaw):
                curr[0], curr[1], curr[2], curr[3] = curr_x + ox, curr_y + oy, lift_z, hook_yaw
                cleared = True
                break
        if not cleared:
            robot.move([curr_x + 0.08, curr_y, lift_z], hook_yaw)

        res = robot.find_color('blue')
        if res is None:
            for ox, oy in ((-0.12, -0.12), (-0.12, 0.12), (0.12, -0.10)):
                if robot.move([curr[0] + ox, curr[1] + oy, lift_z], hook_yaw):
                    curr[0], curr[1], curr[2], curr[3] = curr[0] + ox, curr[1] + oy, lift_z, hook_yaw
                    res = robot.find_color('blue')
                    if res is not None:
                        break
        if res is None:
            break

        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        cube_yaw = float(new_cube_yaw)
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 3:
            break

        def rehook_pose(dy_h, margin, yaw):
            cc = math.cos(yaw)
            ss = math.sin(yaw)
            rhe = cube_half_ext(yaw, cube_yaw)
            thx = ncx + (rhe + margin) * cc
            thy = ncy + (rhe + margin) * ss
            return thx - (hook_dx_inner * cc - dy_h * ss), thy - (hook_dx_inner * ss + dy_h * cc)

        theta_base = math.atan2(ncy - base_y, ncx - base_x)
        yaw_opt = theta_base - math.atan2(0.0625, hook_dx_inner)
        alt_dy_raw = 0.076 if ncy >= 0.0 else 0.050

        rehook_cands = []
        dy0 = clamp_dy(0.0625, 0.0, cube_yaw)
        alt_dy0 = clamp_dy(alt_dy_raw, 0.0, cube_yaw)
        for margin in (0.026, 0.018, 0.012):
            px, py = rehook_pose(dy0, margin, 0.0)
            rehook_cands.append((px, py, 0.0, dy0, margin))
        if abs(alt_dy0 - dy0) > 0.003:
            px, py = rehook_pose(alt_dy0, 0.018, 0.0)
            rehook_cands.append((px, py, 0.0, alt_dy0, 0.018))

        ang_yaws = []
        for yaw in (yaw_opt, -0.20, -0.35, -0.50, -0.70, 0.12):
            if -1.05 <= yaw <= 0.55 and all(abs(yaw - prev) > 0.06 for prev in ang_yaws):
                ang_yaws.append(yaw)
        ang_scored = []
        for yaw in ang_yaws:
            dy_c = clamp_dy(0.0625, yaw, cube_yaw)
            px, py = rehook_pose(dy_c, 0.018, yaw)
            ang_scored.append((math.hypot(px - base_x, py - base_y), yaw, dy_c))
        ang_scored.sort(key=lambda item: item[0])

        for _, yaw, dy_c in ang_scored:
            for margin in (0.020, 0.012):
                px, py = rehook_pose(dy_c, margin, yaw)
                rehook_cands.append((px, py, yaw, dy_c, margin))

        px, py = rehook_pose(dy0, 0.006, 0.0)
        rehook_cands.append((px, py, 0.0, dy0, 0.006))

        found_rehook = False
        rehook_lzs = [lift_z]
        for lz in (tz + 0.08, tz + 0.065):
            if all(abs(lz - prev) > 0.005 for prev in rehook_lzs):
                rehook_lzs.append(lz)

        for px, py, yaw, dy_h, margin in rehook_cands:
            for lz in rehook_lzs:
                if try_move(px, py, lz, yaw):
                    for dz in (tz + 0.008, tz + 0.015, tz + 0.020):
                        if robot.move([px, py, dz], yaw):
                            hook_x, hook_y, hook_yaw, hook_dy, hook_margin, down_z, lift_z = px, py, yaw, dy_h, margin, dz, lz
                            curr[0], curr[1], curr[2], curr[3] = px, py, dz, yaw
                            found_rehook = True
                            break
                    if found_rehook:
                        break
            if found_rehook:
                break
        if not found_rehook:
            break

    ctx['curr_pose'] = curr
    ctx['cube_yaw'] = cube_yaw