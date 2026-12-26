def perceive(robot, ctx):
    pts = np.asarray(robot.color_points('red'), dtype=float)
    if pts.ndim == 2 and len(pts) > 0:
        valid = np.all(np.isfinite(pts), axis=1)
        pts = pts[valid]
    else:
        pts = np.empty((0, 3), dtype=float)

    if len(pts) >= 10:
        z_top = float(np.percentile(pts[:, 2], 98))
        top = pts[pts[:, 2] >= z_top - 0.012]
        if len(top) < 10:
            top = pts[pts[:, 2] >= z_top - 0.02]
        if len(top) < 10:
            top = pts

        x_min = float(np.percentile(top[:, 0], 0.5))
        x_max = float(np.percentile(top[:, 0], 99.5))
        span_x = x_max - x_min
        tool_x = 0.5 * (x_min + (x_max - 0.20))

        handle = top[top[:, 0] < tool_x + 0.135]
        handle_span_ok = False
        if len(handle) >= 10:
            hy_min = float(np.percentile(handle[:, 1], 1.0))
            hy_max = float(np.percentile(handle[:, 1], 99.0))
            tool_y = 0.5 * (hy_min + hy_max)
            handle_span_ok = abs((hy_max - hy_min) - 0.05) < 0.012
        else:
            y_min = float(np.percentile(top[:, 1], 0.5))
            y_max = float(np.percentile(top[:, 1], 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.10))

        hook_only = top[top[:, 1] > tool_y + 0.04]
        if len(hook_only) >= 10:
            hx_min = float(np.percentile(hook_only[:, 0], 1.0))
            hx_max = float(np.percentile(hook_only[:, 0], 99.0))
            hx_span = hx_max - hx_min
            tx_hook = 0.5 * ((hx_min - 0.15) + (hx_max - 0.20))
            if abs(hx_span - 0.05) < 0.015:
                if abs(span_x - 0.20) > 0.015:
                    tool_x = tx_hook
                elif abs(tx_hook - tool_x) < 0.025:
                    tool_x = 0.5 * (tool_x + tx_hook)
            elif abs(tx_hook - tool_x) < 0.025:
                tool_x = 0.5 * (tool_x + tx_hook)

            hy_hook_max = float(np.percentile(hook_only[:, 1], 99.0))
            ty_hook = hy_hook_max - 0.10
            if not handle_span_ok and abs(ty_hook - tool_y) < 0.025:
                tool_y = ty_hook
            elif abs(ty_hook - tool_y) < 0.02:
                tool_y = 0.75 * tool_y + 0.25 * ty_hook

            handle2 = top[(top[:, 0] < tool_x + 0.135) & (top[:, 1] < tool_y + 0.038)]
            if len(handle2) >= 15:
                hy2_min = float(np.percentile(handle2[:, 1], 1.0))
                hy2_max = float(np.percentile(handle2[:, 1], 99.0))
                if abs((hy2_max - hy2_min) - 0.05) < 0.012:
                    tool_y = 0.5 * (hy2_min + hy2_max)

        top_strict = top[top[:, 2] >= z_top - 0.008]
        if len(top_strict) >= 10:
            tool_z = float(np.median(top_strict[:, 2]) - 0.025)
        else:
            tool_z = float(np.median(top[:, 2]) - 0.025)
    else:
        red_res = robot.find_color('red')
        if red_res is not None:
            rxyz, ryaw = red_res
            tool_x = float(rxyz[0]) - 0.10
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

    grasp_dx = 0.025
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10

    robot.open()
    grasped = False
    for dx in (0.025, 0.030, 0.035, 0.045, 0.060, 0.075):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.125, tz + 0.085, tz + 0.075):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (grasp_z, grasp_z + 0.004, grasp_z + 0.008):
                    if robot.move([cand_x, grasp_y, gz], 0.0):
                        grasp_dx = dx
                        lift_z = min(lz, tz + 0.10)
                        grasped = True
                        break
                if grasped:
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if grasped:
            break

    robot.close()

    for lz in (lift_z, tz + 0.085, tz + 0.072, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            lift_z = lz
            break

    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    lift_z = float(ctx['lift_z'])
    down_z = float(ctx['down_z'])
    tz = float(ctx['tool_xyz'][2])
    start_x = float(ctx.get('grasp_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    start_y = float(ctx.get('grasp_y', ctx['tool_xyz'][1]))

    def build_candidates(tx_c, ty_c, cyaw_c):
        phi = math.atan2(ty_c - base_y, tx_c - base_x)
        alpha = math.atan2(0.0625, max(0.05, hook_dx_inner))
        alpha_wide = math.atan2(0.072, max(0.05, hook_dx_inner))
        mid_dy = 0.0625
        cube_half_0 = 0.02 * (abs(math.cos(cyaw_c)) + abs(math.sin(cyaw_c)))

        theta_list = []
        for raw_t in (phi - alpha, phi - 0.5 * alpha, phi, phi - alpha_wide):
            clamped = max(-1.05, min(1.05, raw_t))
            if abs(clamped) > 0.05:
                dup = False
                for pt in theta_list:
                    if abs(clamped - pt) < 0.07:
                        dup = True
                        break
                if not dup:
                    theta_list.append(clamped)

        angled = []
        for theta in theta_list:
            ct = math.cos(theta)
            st = math.sin(theta)
            cht = 0.02 * (abs(math.cos(cyaw_c - theta)) + abs(math.sin(cyaw_c - theta)))
            max_safe_dy = 0.10 - cht - 0.004
            dy_opts = [mid_dy]
            if max_safe_dy > mid_dy + 0.006:
                dy_opts.append(min(0.072, max_safe_dy))
            for margin in (0.024, 0.015):
                for dy_t in dy_opts:
                    px = tx_c + (cht + margin) * ct
                    py = ty_c + (cht + margin) * st
                    hx = px - (hook_dx_inner * ct - dy_t * st)
                    hy = py - (hook_dx_inner * st + dy_t * ct)
                    dist = math.hypot(hx - base_x, hy - base_y)
                    angled.append((dist, margin, dy_t, theta))
        angled.sort(key=lambda item: item[0])

        out = []
        cube_dist = math.hypot(tx_c - base_x, ty_c - base_y)
        if abs(ty_c) > 0.35 or cube_dist > 0.90:
            for item in angled[:4]:
                out.append((item[1], item[2], item[3]))
            out.append((0.025, mid_dy, 0.0))
            out.append((0.016, mid_dy, 0.0))
            for item in angled[4:]:
                out.append((item[1], item[2], item[3]))
        else:
            out.append((0.025, mid_dy, 0.0))
            out.append((0.016, mid_dy, 0.0))
            for item in angled:
                out.append((item[1], item[2], item[3]))

        for theta in [0.0] + theta_list[:3]:
            out.append((0.009, mid_dy, theta))
        out.append((0.004, mid_dy, 0.0))

        safe_min_dy = 0.025 + cube_half_0 + 0.003
        safe_max_dy = 0.100 - cube_half_0 - 0.003
        if safe_min_dy <= safe_max_dy:
            if ty_c < 0.0:
                out.append((0.020, safe_min_dy, 0.0))
            else:
                out.append((0.020, safe_max_dy, 0.0))
        return out

    def try_lower(cand_x, cand_y, theta, cur_x, cur_y):
        lz_opts = (lift_z, tz + 0.072) if abs(lift_z - (tz + 0.072)) > 0.01 else (lift_z,)
        for lz in lz_opts:
            ok_lift = False
            if robot.move([cand_x, cand_y, lz], theta):
                ok_lift = True
            else:
                mid_x = max(base_x + 0.30, min(cand_x, 0.5 * (cur_x + cand_x)))
                mid_y = 0.5 * (cur_y + cand_y)
                if mid_x < cand_x - 0.04:
                    if robot.move([mid_x, cand_y, lz], theta) and robot.move([cand_x, cand_y, lz], theta):
                        ok_lift = True
                if not ok_lift:
                    if robot.move([mid_x, mid_y, lz], 0.5 * theta) and robot.move([cand_x, cand_y, lz], theta):
                        ok_lift = True
            if ok_lift:
                for dz in (down_z, tz + 0.014, tz + 0.018):
                    if robot.move([cand_x, cand_y, dz], theta):
                        return True, dz, lz
                robot.move([cand_x, cand_y, lz], theta)
        return False, down_z, lift_z

    cands = build_candidates(cx, cy, cube_yaw)
    hook_x = None
    hook_y = None
    hook_theta = 0.0
    chosen_dy = 0.0625
    chosen_down_z = down_z
    chosen_lift_z = lift_z
    chosen_cube_half_t = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))

    for margin, dy_t, theta in cands:
        ct = math.cos(theta)
        st = math.sin(theta)
        cht = 0.02 * (abs(math.cos(cube_yaw - theta)) + abs(math.sin(cube_yaw - theta)))
        px = cx + (cht + margin) * ct
        py = cy + (cht + margin) * st
        cand_x = px - (hook_dx_inner * ct - dy_t * st)
        cand_y = py - (hook_dx_inner * st + dy_t * ct)
        ok, act_dz, act_lz = try_lower(cand_x, cand_y, theta, start_x, start_y)
        if ok:
            hook_x = cand_x
            hook_y = cand_y
            hook_theta = theta
            chosen_dy = dy_t
            chosen_down_z = act_dz
            chosen_lift_z = act_lz
            chosen_cube_half_t = cht
            break

    if hook_x is None:
        cube_half_0 = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))
        hook_theta = 0.0
        chosen_dy = 0.0625
        hook_x = cx + cube_half_0 + 0.015 - hook_dx_inner
        hook_y = cy - 0.0625
        robot.move([hook_x, hook_y, lift_z], 0.0)
        robot.move([hook_x, hook_y, down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_theta'] = hook_theta
    ctx['hook_dy'] = chosen_dy
    ctx['down_z'] = chosen_down_z
    ctx['lift_z'] = chosen_lift_z
    ctx['cube_half_t'] = chosen_cube_half_t


def pull(robot, ctx):
    if ctx.get('cube_xyz') is None or ctx.get('hook_x') is None:
        return

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    hook_theta = float(ctx.get('hook_theta', 0.0))
    hook_dy = float(ctx['hook_dy'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])
    cube_half_t = float(ctx.get('cube_half_t', 0.02))

    def move_clear(cx_t, cy_t, theta_t, lz_t):
        ct_l = math.cos(theta_t)
        st_l = math.sin(theta_t)
        used_lz = lz_t
        lifted = False
        for lz in (lz_t, tz + 0.10, tz + 0.085, tz + 0.068, tz + 0.055):
            if robot.move([cx_t, cy_t, lz], theta_t):
                used_lz = lz
                lifted = True
                break
        if not lifted:
            used_lz = max(lz_t, tz + 0.072)
        for offset in (0.12, 0.16):
            ax = cx_t + offset * st_l
            ay = cy_t - offset * ct_l
            if robot.move([ax, ay, used_lz], theta_t):
                return ax, ay, used_lz
        bx = cx_t - 0.10 * ct_l
        by = cy_t - 0.10 * st_l
        if robot.move([bx, by, used_lz], theta_t):
            return bx, by, used_lz
        if robot.move([cx_t - 0.08, cy_t - 0.08, used_lz], 0.0):
            return cx_t - 0.08, cy_t - 0.08, used_lz
        robot.move([cx_t, cy_t - 0.08, used_lz], theta_t)
        return cx_t, cy_t - 0.08, used_lz

    def rehook_cube(ncx, ncy, nyaw, cur_x, cur_y, cur_lz):
        phi = math.atan2(ncy - base_y, ncx - base_x)
        alpha = math.atan2(0.0625, max(0.05, hook_dx_inner))
        alpha_wide = math.atan2(0.072, max(0.05, hook_dx_inner))
        mid_dy = 0.0625
        cube_half_0 = 0.02 * (abs(math.cos(nyaw)) + abs(math.sin(nyaw)))

        theta_list = []
        for raw_t in (phi - alpha, phi - 0.5 * alpha, phi, phi - alpha_wide):
            clamped = max(-1.05, min(1.05, raw_t))
            if abs(clamped) > 0.05:
                dup = False
                for pt in theta_list:
                    if abs(clamped - pt) < 0.07:
                        dup = True
                        break
                if not dup:
                    theta_list.append(clamped)

        angled = []
        for theta in theta_list:
            ct_r = math.cos(theta)
            st_r = math.sin(theta)
            cht_r = 0.02 * (abs(math.cos(nyaw - theta)) + abs(math.sin(nyaw - theta)))
            max_safe_dy = 0.10 - cht_r - 0.004
            dy_opts = [mid_dy]
            if max_safe_dy > mid_dy + 0.006:
                dy_opts.append(min(0.072, max_safe_dy))
            for margin in (0.020, 0.014):
                for dy_t in dy_opts:
                    px = ncx + (cht_r + margin) * ct_r
                    py = ncy + (cht_r + margin) * st_r
                    hx = px - (hook_dx_inner * ct_r - dy_t * st_r)
                    hy = py - (hook_dx_inner * st_r + dy_t * ct_r)
                    angled.append((math.hypot(hx - base_x, hy - base_y), margin, dy_t, theta))
        angled.sort(key=lambda item: item[0])

        cands = []
        cube_dist = math.hypot(ncx - base_x, ncy - base_y)
        if abs(ncy) > 0.35 or cube_dist > 0.90:
            for item in angled[:4]:
                cands.append((item[1], item[2], item[3]))
            cands.append((0.024, mid_dy, 0.0))
            cands.append((0.014, mid_dy, 0.0))
            for item in angled[4:]:
                cands.append((item[1], item[2], item[3]))
        else:
            cands.append((0.024, mid_dy, 0.0))
            cands.append((0.014, mid_dy, 0.0))
            for item in angled:
                cands.append((item[1], item[2], item[3]))
        for theta in [0.0] + theta_list[:2]:
            cands.append((0.008, mid_dy, theta))

        safe_min_dy = 0.025 + cube_half_0 + 0.003
        safe_max_dy = 0.100 - cube_half_0 - 0.003
        if safe_min_dy <= safe_max_dy:
            if ncy < 0.0:
                cands.append((0.020, safe_min_dy, 0.0))
            else:
                cands.append((0.020, safe_max_dy, 0.0))

        lz_opts = (lift_z, cur_lz, tz + 0.072)
        for margin, dy_t, theta in cands:
            rct = math.cos(theta)
            rst = math.sin(theta)
            rch = 0.02 * (abs(math.cos(nyaw - theta)) + abs(math.sin(nyaw - theta)))
            px = ncx + (rch + margin) * rct
            py = ncy + (rch + margin) * rst
            cand_x = px - (hook_dx_inner * rct - dy_t * rst)
            cand_y = py - (hook_dx_inner * rst + dy_t * rct)
            for lz in lz_opts:
                ok_lz = False
                if robot.move([cand_x, cand_y, lz], theta):
                    ok_lz = True
                else:
                    mid_x = max(base_x + 0.30, min(cand_x, 0.5 * (cur_x + cand_x)))
                    mid_y = 0.5 * (cur_y + cand_y)
                    if mid_x < cand_x - 0.04:
                        if robot.move([mid_x, cand_y, lz], theta) and robot.move([cand_x, cand_y, lz], theta):
                            ok_lz = True
                    if not ok_lz:
                        if robot.move([mid_x, mid_y, lz], 0.5 * theta) and robot.move([cand_x, cand_y, lz], theta):
                            ok_lz = True
                if ok_lz:
                    for dz in (down_z, tz + 0.014, tz + 0.018):
                        if robot.move([cand_x, cand_y, dz], theta):
                            return True, cand_x, cand_y, theta, dy_t, dz, lz, rch
                    robot.move([cand_x, cand_y, lz], theta)
        return False, cur_x, cur_y, hook_theta, hook_dy, down_z, cur_lz, cube_half_t

    for attempt in range(4):
        ct = math.cos(hook_theta)
        st = math.sin(hook_theta)
        hook_wx = hook_x + (hook_dx_inner * ct - hook_dy * st)
        hook_wy = hook_y + (hook_dx_inner * st + hook_dy * ct)
        est_cx0 = hook_wx - (cube_half_t + 0.015) * ct
        est_cy0 = hook_wy - (cube_half_t + 0.015) * st

        eps = 0.028
        dir_x = -math.cos(hook_theta - eps)
        dir_y = -math.sin(hook_theta - eps)

        step_size = 0.04
        max_pull = 0.72
        curr_x = hook_x
        curr_y = hook_y
        curr_dz = down_z
        n_steps = int(math.ceil(max_pull / step_size))

        for i in range(1, n_steps + 1):
            s = min(max_pull, i * step_size)
            nx = hook_x + s * dir_x
            ny = hook_y + s * dir_y
            est_cx = est_cx0 + s * dir_x
            est_cy = est_cy0 + s * dir_y
            est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
            tcp_dist = math.hypot(nx - base_x, ny - base_y)

            moved = False
            if robot.move([nx, ny, curr_dz], hook_theta):
                curr_x = nx
                curr_y = ny
                moved = True
            else:
                s_half = max(0.0, s - 0.5 * step_size)
                hx = hook_x + s_half * dir_x
                hy = hook_y + s_half * dir_y
                if math.hypot(hx - curr_x, hy - curr_y) > 0.01:
                    if robot.move([hx, hy, curr_dz], hook_theta):
                        curr_x = hx
                        curr_y = hy
                for alt_dz in (tz + 0.014, tz + 0.019):
                    if curr_dz < alt_dz - 0.001 and robot.move([nx, ny, alt_dz], hook_theta):
                        curr_dz = alt_dz
                        curr_x = nx
                        curr_y = ny
                        moved = True
                        break

            if not moved:
                break

            if est_dist <= 0.40 or est_cx <= -0.35 or tcp_dist <= 0.24:
                break

        away_x, away_y, used_lz = move_clear(curr_x, curr_y, hook_theta, lift_z)

        res = robot.find_color('blue')
        if res is None:
            ax2 = away_x - 0.14 * ct
            ay2 = away_y - 0.14 * st
            if robot.move([ax2, ay2, used_lz], hook_theta):
                away_x, away_y = ax2, ay2
            res = robot.find_color('blue')
        if res is None:
            if robot.move([max(base_x + 0.28, away_x - 0.14), away_y, used_lz], 0.0):
                away_x = max(base_x + 0.28, away_x - 0.14)
            res = robot.find_color('blue')
        if res is None:
            break

        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.52 or attempt == 3:
            break

        ok, hook_x, hook_y, hook_theta, hook_dy, down_z, lift_z, cube_half_t = rehook_cube(
            ncx, ncy, float(new_cube_yaw), away_x, away_y, used_lz
        )
        if not ok:
            break