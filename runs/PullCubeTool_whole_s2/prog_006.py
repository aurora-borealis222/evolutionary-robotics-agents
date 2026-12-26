def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]

    if len(pts) == 0:
        tool_res = robot.find_color('red')
        if tool_res is not None:
            txyz, tyaw = tool_res
            ctx['tool_xyz'] = np.array(txyz, dtype=float)
            ctx['tool_yaw'] = float(tyaw)
        else:
            ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
            ctx['tool_yaw'] = 0.0
    else:
        z_top = float(np.percentile(pts[:, 2], 98.5))
        top = pts[pts[:, 2] >= z_top - 0.010]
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
            tool_y_bounds = 0.5 * (hy_min + hy_max)
            tool_y_med = float(np.median(handle[:, 1]))
            tool_y = 0.6 * tool_y_bounds + 0.4 * tool_y_med
        else:
            y_min = float(np.percentile(top[:, 1], 0.5))
            y_max = float(np.percentile(top[:, 1], 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

        hook_ext = top[(top[:, 0] >= tool_x + 0.14) & (top[:, 1] >= tool_y + 0.03)]
        if len(hook_ext) >= 10:
            tool_x_hook = float(np.median(hook_ext[:, 0])) - 0.175
            if abs(tool_x_hook - tool_x) < 0.015:
                tool_x = 0.7 * tool_x + 0.3 * tool_x_hook

            hk_y_max = float(np.percentile(hook_ext[:, 1], 99.0))
            tool_y_hook = hk_y_max - 0.1
            tool_y_hk_med = float(np.median(hook_ext[:, 1])) - 0.0625
            if abs(tool_y_hook - tool_y) < 0.015:
                tool_y = 0.65 * tool_y + 0.35 * tool_y_hook
            if abs(tool_y_hk_med - tool_y) < 0.015:
                tool_y = 0.75 * tool_y + 0.25 * tool_y_hk_med
        else:
            hook_pts = top[top[:, 0] >= tool_x + 0.155]
            if len(hook_pts) >= 10:
                hk_y_max = float(np.percentile(hook_pts[:, 1], 99.0))
                tool_y_hook = hk_y_max - 0.1
                if abs(tool_y_hook - tool_y) < 0.015:
                    tool_y = 0.7 * tool_y + 0.3 * tool_y_hook

        top_tight = pts[pts[:, 2] >= z_top - 0.008]
        if len(top_tight) < 10:
            top_tight = top
        tool_z = float(np.median(top_tight[:, 2]) - 0.025)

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
    for dx in (0.025, 0.03, 0.04, 0.05):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.085, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (tz, tz + 0.006, tz - 0.004):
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
    if not math.isfinite(cube_yaw):
        cube_yaw = 0.0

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
        for frac in (0.5, 0.35, 0.7):
            mx = curr[0] + frac * (x - curr[0])
            my = curr[1] + frac * (y - curr[1])
            mz = max(z, tz + 0.065)
            myaw = curr[3] + frac * (yaw - curr[3])
            if math.hypot(mx - curr[0], my - curr[1]) > 0.015 or abs(myaw - curr[3]) > 0.05:
                if robot.move([mx, my, mz], myaw):
                    curr[0], curr[1], curr[2], curr[3] = mx, my, mz, myaw
                    if robot.move([x, y, z], yaw):
                        curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
                        return True
        return False

    def cube_half_ext(yaw):
        rel = cube_yaw - yaw
        return 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))

    def clamp_dy(dy_h, yaw):
        he = cube_half_ext(yaw)
        lo = min(0.0625, 0.025 + he + 0.002)
        hi = max(0.0625, 0.100 - he - 0.002)
        return max(lo, min(hi, dy_h))

    def pose_for(dy_h, margin, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        he = cube_half_ext(yaw)
        target_hx = cx + (he + margin) * c
        target_hy = cy + (he + margin) * s
        off_x = hook_dx_inner * c - dy_h * s
        off_y = hook_dx_inner * s + dy_h * c
        return target_hx - off_x, target_hy - off_y

    def pull_perp(yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return abs((cy - base_y) * c - (cx - base_x) * s)

    candidates = []

    zero_cands = []
    dy0 = clamp_dy(base_hook_dy, 0.0)
    for margin in (0.028, 0.020, 0.012, 0.006):
        px, py = pose_for(dy0, margin, 0.0)
        zero_cands.append((px, py, 0.0, dy0, margin))

    alt_dy0 = clamp_dy(0.072 if cy >= 0.0 else 0.052, 0.0)
    if abs(alt_dy0 - dy0) > 0.003:
        for margin in (0.020, 0.010):
            px, py = pose_for(alt_dy0, margin, 0.0)
            zero_cands.append((px, py, 0.0, alt_dy0, margin))

    theta_base = math.atan2(cy - base_y, cx - base_x)
    yaw_opt = theta_base - math.atan2(base_hook_dy, hook_dx_inner)
    raw_yaws = [
        yaw_opt,
        theta_base,
        yaw_opt - 0.15,
        yaw_opt + 0.15,
        theta_base - 0.25,
        theta_base + 0.25,
        -0.18, -0.32, -0.45, -0.60, -0.78, -0.95,
        0.12, 0.28, 0.45, 0.65,
    ]
    yaw_unique = []
    for yv in raw_yaws:
        if yv < -1.25 or yv > 0.85:
            continue
        if all(abs(yv - prev) > 0.06 for prev in yaw_unique):
            yaw_unique.append(yv)

    angled = []
    for yv in yaw_unique:
        dy_y = clamp_dy(base_hook_dy, yv)
        px, py = pose_for(dy_y, 0.018, yv)
        dist = math.hypot(px - base_x, py - base_y)
        perp = pull_perp(yv)
        score = dist + (0.25 if perp > 0.48 else 0.0)
        angled.append((score, yv, dy_y))
    angled.sort(key=lambda item: item[0])

    angled_cands = []
    for _, yv, dy_y in angled:
        for margin in (0.024, 0.015, 0.008):
            px, py = pose_for(dy_y, margin, yv)
            angled_cands.append((px, py, yv, dy_y, margin))
        outer_dy = clamp_dy(0.078, yv)
        if abs(outer_dy - dy_y) > 0.004:
            px, py = pose_for(outer_dy, 0.012, yv)
            angled_cands.append((px, py, yv, outer_dy, 0.012))

    if abs(cy - base_y) >= 0.42:
        candidates = angled_cands + zero_cands
    else:
        candidates = zero_cands + angled_cands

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
        px, py = pose_for(dy0, 0.015, 0.0)
        ctx['hook_x'] = px
        ctx['hook_y'] = py
        ctx['hook_yaw'] = 0.0
        ctx['hook_dy'] = dy0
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
    down_z = ctx['down_z']
    lift_z = max(ctx['lift_z'], float(ctx['tool_xyz'][2]) + 0.065)
    tz = float(ctx['tool_xyz'][2])
    curr_cube_yaw = float(ctx.get('cube_yaw', 0.0))
    if not math.isfinite(curr_cube_yaw):
        curr_cube_yaw = 0.0
    prev_cube_xyz = ctx.get('cube_xyz', None)
    curr = list(ctx.get('curr_pose', [hook_x, hook_y, down_z, hook_yaw]))

    def try_move(x, y, z, yaw):
        if robot.move([x, y, z], yaw):
            curr[0], curr[1], curr[2], curr[3] = x, y, z, yaw
            return True
        for frac in (0.5, 0.35, 0.7):
            mx = curr[0] + frac * (x - curr[0])
            my = curr[1] + frac * (y - curr[1])
            mz = max(z, tz + 0.065)
            myaw = curr[3] + frac * (yaw - curr[3])
            if math.hypot(mx - curr[0], my - curr[1]) > 0.015 or abs(myaw - curr[3]) > 0.05:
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
        lo = min(0.0625, 0.025 + he + 0.002)
        hi = max(0.0625, 0.100 - he - 0.002)
        return max(lo, min(hi, dy_h))

    for attempt in range(4):
        c = math.cos(hook_yaw)
        s = math.sin(hook_yaw)
        pull_dx = -c
        pull_dy = -s

        he = cube_half_ext(hook_yaw, curr_cube_yaw)
        est_cx = hook_x + (hook_dx_inner * c - hook_dy * s) - (he + hook_margin) * c
        est_cy = hook_y + (hook_dx_inner * s + hook_dy * c) - (he + hook_margin) * s

        desired_dist = 0.42
        v0x = est_cx - base_x
        v0y = est_cy - base_y
        s_closest = max(0.0, -(v0x * pull_dx + v0y * pull_dy))
        perp_sq = max(0.0, (v0x * v0x + v0y * v0y) - s_closest * s_closest)
        if perp_sq < desired_dist * desired_dist:
            s_target = max(0.0, s_closest - math.sqrt(desired_dist * desired_dist - perp_sq))
        else:
            s_target = s_closest

        if pull_dx < -0.1:
            max_s_x = max(0.0, (est_cx - (-0.35)) / (-pull_dx))
            s_target = min(s_target, max_s_x)
        s_target = min(s_target, 0.60)

        steps = max(1, int(math.ceil(s_target / 0.045)))
        curr_x, curr_y = hook_x, hook_y
        if s_target > 0.01:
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

        res = None
        for ox, oy in ((0.0, -0.12), (0.08 * c, -0.10), (0.0, 0.12), (-0.08, -0.12)):
            if robot.move([curr_x + ox, curr_y + oy, lift_z], hook_yaw):
                curr[0], curr[1], curr[2], curr[3] = curr_x + ox, curr_y + oy, lift_z, hook_yaw
                res = robot.find_color('blue')
                if res is not None:
                    break
        if res is None:
            res = robot.find_color('blue')
        if res is None:
            break

        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        if math.isfinite(float(new_cube_yaw)):
            curr_cube_yaw = float(new_cube_yaw)

        moved_dist = 1.0
        if prev_cube_xyz is not None:
            moved_dist = math.hypot(ncx - float(prev_cube_xyz[0]), ncy - float(prev_cube_xyz[1]))
        prev_cube_xyz = np.array(new_cube_xyz, dtype=float)
        ctx['cube_xyz'] = prev_cube_xyz
        ctx['cube_yaw'] = curr_cube_yaw

        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.56 or attempt == 3:
            break

        def rehook_pose(dy_h, margin, yaw):
            cc = math.cos(yaw)
            ss = math.sin(yaw)
            he_r = cube_half_ext(yaw, curr_cube_yaw)
            thx = ncx + (he_r + margin) * cc
            thy = ncy + (he_r + margin) * ss
            return thx - (hook_dx_inner * cc - dy_h * ss), thy - (hook_dx_inner * ss + dy_h * cc)

        def rehook_perp(yaw):
            cc = math.cos(yaw)
            ss = math.sin(yaw)
            return abs((ncy - base_y) * cc - (ncx - base_x) * ss)

        theta_base = math.atan2(ncy - base_y, ncx - base_x)
        yaw_opt = theta_base - math.atan2(0.0625, hook_dx_inner)

        margins = (0.032, 0.022, 0.014) if moved_dist < 0.02 else (0.026, 0.018, 0.010)
        dy_options = (0.0625, 0.055 if ncy < 0.0 else 0.070) if moved_dist < 0.02 else (0.0625,)

        zero_rehook = []
        for dy_raw in dy_options:
            dy_0 = clamp_dy(dy_raw, 0.0, curr_cube_yaw)
            for margin in margins:
                px, py = rehook_pose(dy_0, margin, 0.0)
                zero_rehook.append((px, py, 0.0, dy_0, margin))

        angled_yaws = []
        for yv in (theta_base, yaw_opt, -0.25, -0.45, -0.70, 0.25, 0.50):
            if -1.25 <= yv <= 0.85 and all(abs(yv - prev) > 0.06 for prev in angled_yaws):
                angled_yaws.append(yv)
        angled_yaws.sort(key=lambda yv: (1 if rehook_perp(yv) > 0.45 else 0, rehook_perp(yv)))

        angled_rehook = []
        for yv in angled_yaws:
            dy_y = clamp_dy(0.0625, yv, curr_cube_yaw)
            for margin in margins:
                px, py = rehook_pose(dy_y, margin, yv)
                angled_rehook.append((px, py, yv, dy_y, margin))

        if abs(ncy - base_y) >= 0.42 or s_target < 0.03:
            rehook_cands = angled_rehook + zero_rehook
        else:
            rehook_cands = zero_rehook + angled_rehook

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