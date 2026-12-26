def perceive(robot, ctx):
    pts = np.asarray(robot.color_points('red'), dtype=float)
    if pts.ndim == 2 and len(pts) > 0:
        valid = np.all(np.isfinite(pts), axis=1)
        pts = pts[valid]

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

    handle = top[top[:, 0] < tool_x + 0.13]
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        tool_y = 0.5 * (hy_min + hy_max)
        if abs((hy_max - hy_min) - 0.05) > 0.015:
            tool_y = 0.5 * (tool_y + float(np.median(handle[:, 1])))
    else:
        y_min = float(np.percentile(top[:, 1], 0.5))
        y_max = float(np.percentile(top[:, 1], 99.5))
        tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.10))

    hook_only = top[top[:, 1] > tool_y + 0.04]
    if len(hook_only) >= 10:
        hx_min = float(np.percentile(hook_only[:, 0], 1.0))
        hx_max = float(np.percentile(hook_only[:, 0], 99.0))
        tx_hook = 0.5 * ((hx_min - 0.15) + (hx_max - 0.20))
        if abs(tx_hook - tool_x) < 0.025:
            if abs(span_x - 0.20) > 0.015:
                tool_x = tx_hook
            else:
                tool_x = 0.5 * (tool_x + tx_hook)
        hy_hook_max = float(np.percentile(hook_only[:, 1], 99.0))
        ty_hook = hy_hook_max - 0.10
        if abs(ty_hook - tool_y) < 0.02:
            tool_y = 0.7 * tool_y + 0.3 * ty_hook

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
    lift_z = tz + 0.10

    robot.open()
    grasped = False
    for dx in (0.025, 0.030, 0.035, 0.045, 0.060):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.085, tz + 0.072):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                if robot.move([cand_x, grasp_y, grasp_z], 0.0) or robot.move([cand_x, grasp_y, grasp_z + 0.004], 0.0):
                    grasp_dx = dx
                    lift_z = lz
                    grasped = True
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if grasped:
            break

    robot.close()

    for lz in (lift_z, tz + 0.085, tz + 0.072, tz + 0.060):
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
    grasp_x = float(ctx.get('grasp_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    grasp_y = float(ctx.get('grasp_y', ctx['tool_xyz'][1]))

    phi = math.atan2(cy - base_y, cx - base_x)
    alpha = math.atan2(0.0625, max(0.05, hook_dx_inner))

    mid_dy = 0.0625
    cands = [
        (0.024, mid_dy, 0.0),
        (0.016, mid_dy, 0.0),
    ]

    theta_list = []
    raw_thetas = (phi - alpha, phi - 0.25, phi, 0.5 * (phi - alpha), -0.25 if cy < 0.0 else 0.15)
    for raw_t in raw_thetas:
        clamped = max(-1.05, min(1.05, raw_t))
        if abs(clamped) > 0.06:
            is_dup = False
            for prev_t in theta_list:
                if abs(clamped - prev_t) < 0.08:
                    is_dup = True
                    break
            if not is_dup:
                theta_list.append(clamped)

    angled = []
    for theta in theta_list:
        ct = math.cos(theta)
        st = math.sin(theta)
        cube_half_t = 0.02 * (abs(math.cos(cube_yaw - theta)) + abs(math.sin(cube_yaw - theta)))
        for margin in (0.024, 0.016):
            px = cx + (cube_half_t + margin) * ct
            py = cy + (cube_half_t + margin) * st
            tx = px - (hook_dx_inner * ct - mid_dy * st)
            ty = py - (hook_dx_inner * st + mid_dy * ct)
            dist = math.hypot(tx - base_x, ty - base_y)
            angled.append((dist, margin, mid_dy, theta))
    angled.sort(key=lambda item: item[0])
    for item in angled:
        cands.append((item[1], item[2], item[3]))

    cube_half_0 = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))
    safe_min_dy = 0.025 + cube_half_0 + 0.006
    safe_max_dy = 0.100 - cube_half_0 - 0.006
    if safe_min_dy <= safe_max_dy:
        if cy < 0.0:
            cands.append((0.020, safe_min_dy, 0.0))
        else:
            cands.append((0.020, safe_max_dy, 0.0))

    cands.append((0.010, mid_dy, 0.0))
    for theta in theta_list[:3]:
        cands.append((0.010, mid_dy, theta))
    cands.append((0.006, mid_dy, 0.0))
    for theta in theta_list[:2]:
        cands.append((0.006, mid_dy, theta))

    lz_opts = []
    for lz in (lift_z, tz + 0.072, tz + 0.055):
        if lz >= tz + 0.052:
            if all(abs(lz - prev) > 0.008 for prev in lz_opts):
                lz_opts.append(lz)
    if not lz_opts:
        lz_opts = [lift_z]

    hook_x = None
    hook_y = None
    hook_theta = 0.0
    chosen_dy = mid_dy
    chosen_down_z = down_z
    chosen_lift_z = lift_z
    chosen_cube_half_t = cube_half_0
    hook_ok = False

    for margin, dy_t, theta in cands:
        ct = math.cos(theta)
        st = math.sin(theta)
        cube_half_t = 0.02 * (abs(math.cos(cube_yaw - theta)) + abs(math.sin(cube_yaw - theta)))
        px = cx + (cube_half_t + margin) * ct
        py = cy + (cube_half_t + margin) * st
        cand_x = px - (hook_dx_inner * ct - dy_t * st)
        cand_y = py - (hook_dx_inner * st + dy_t * ct)

        ok_lift = False
        active_lz = lift_z
        for lz in lz_opts:
            if robot.move([cand_x, cand_y, lz], theta):
                active_lz = lz
                ok_lift = True
                break
            mid_x = max(base_x + 0.28, min(cand_x, 0.5 * (grasp_x + cand_x)))
            if mid_x < cand_x - 0.04:
                if robot.move([mid_x, cand_y, lz], theta) and robot.move([cand_x, cand_y, lz], theta):
                    active_lz = lz
                    ok_lift = True
                    break
                mid_y = 0.5 * (grasp_y + cand_y)
                if abs(mid_y - cand_y) > 0.05:
                    if (robot.move([mid_x, mid_y, lz], theta)
                            and robot.move([mid_x, cand_y, lz], theta)
                            and robot.move([cand_x, cand_y, lz], theta)):
                        active_lz = lz
                        ok_lift = True
                        break

        if ok_lift:
            for dz in (down_z, tz + 0.014, tz + 0.018):
                if robot.move([cand_x, cand_y, dz], theta):
                    hook_x = cand_x
                    hook_y = cand_y
                    hook_theta = theta
                    chosen_dy = dy_t
                    chosen_down_z = dz
                    chosen_lift_z = active_lz
                    chosen_cube_half_t = cube_half_t
                    hook_ok = True
                    break
            if hook_ok:
                break
            robot.move([cand_x, cand_y, active_lz], theta)

    if hook_x is None:
        hook_theta = 0.0
        chosen_dy = mid_dy
        hook_x = cx + cube_half_0 + 0.015 - hook_dx_inner
        hook_y = cy - mid_dy
        if robot.move([hook_x, hook_y, down_z], 0.0) or robot.move([hook_x, hook_y, tz + 0.014], 0.0):
            hook_ok = True

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_theta'] = hook_theta
    ctx['hook_dy'] = chosen_dy
    ctx['down_z'] = chosen_down_z
    ctx['lift_z'] = chosen_lift_z
    ctx['cube_half_t'] = chosen_cube_half_t
    ctx['hook_ok'] = hook_ok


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
    grasp_x = float(ctx.get('grasp_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    grasp_y = float(ctx.get('grasp_y', ctx['tool_xyz'][1]))
    cube_half_t = float(ctx.get('cube_half_t', 0.02))
    hook_ok = bool(ctx.get('hook_ok', True))

    for attempt in range(4):
        ct = math.cos(hook_theta)
        st = math.sin(hook_theta)
        hook_wx = hook_x + (hook_dx_inner * ct - hook_dy * st)
        hook_wy = hook_y + (hook_dx_inner * st + hook_dy * ct)
        est_cx0 = hook_wx - (cube_half_t + 0.015) * ct
        est_cy0 = hook_wy - (cube_half_t + 0.015) * st

        eps = 0.03
        dir_x = -math.cos(hook_theta - eps)
        dir_y = -math.sin(hook_theta - eps)

        step_size = 0.04
        max_pull = 0.70
        curr_x = hook_x
        curr_y = hook_y
        curr_dz = down_z
        curr_s = 0.0

        if hook_ok:
            while curr_s < max_pull - 1e-6:
                s = min(max_pull, curr_s + step_size)
                nx = hook_x + s * dir_x
                ny = hook_y + s * dir_y
                moved = False

                if robot.move([nx, ny, curr_dz], hook_theta):
                    moved = True
                elif curr_dz < tz + 0.013 and robot.move([nx, ny, tz + 0.014], hook_theta):
                    curr_dz = tz + 0.014
                    moved = True
                elif curr_dz < tz + 0.017 and robot.move([nx, ny, tz + 0.018], hook_theta):
                    curr_dz = tz + 0.018
                    moved = True
                else:
                    s_half = min(max_pull, curr_s + 0.02)
                    hx = hook_x + s_half * dir_x
                    hy = hook_y + s_half * dir_y
                    if s_half > curr_s + 0.005 and robot.move([hx, hy, curr_dz], hook_theta):
                        s = s_half
                        nx = hx
                        ny = hy
                        moved = True

                if not moved:
                    break

                curr_s = s
                curr_x = nx
                curr_y = ny
                est_cx = est_cx0 + curr_s * dir_x
                est_cy = est_cy0 + curr_s * dir_y
                est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
                tcp_dist = math.hypot(curr_x - base_x, curr_y - base_y)

                if est_dist <= 0.44 or tcp_dist <= 0.24 or curr_x <= base_x + 0.18:
                    break

        used_lz = lift_z
        for lz in (lift_z, tz + 0.085, tz + 0.070, tz + 0.058):
            if robot.move([curr_x, curr_y, lz], hook_theta):
                used_lz = lz
                break

        away_x = curr_x + 0.12 * st
        away_y = curr_y - 0.12 * ct
        if not robot.move([away_x, away_y, used_lz], hook_theta):
            if not robot.move([curr_x - 0.08, curr_y - 0.08, used_lz], 0.0):
                robot.move([curr_x, curr_y - 0.08, used_lz], hook_theta)

        res = robot.find_color('blue')
        if res is None:
            if not robot.move([curr_x - 0.12, curr_y - 0.10, used_lz], 0.0):
                robot.move([grasp_x, grasp_y, used_lz], 0.0)
            res = robot.find_color('blue')
        if res is None:
            break

        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.53 or attempt == 3:
            break

        phi = math.atan2(ncy - base_y, ncx - base_x)
        alpha = math.atan2(0.0625, max(0.05, hook_dx_inner))
        mid_dy = 0.0625
        rehook_cands = [
            (0.024, mid_dy, 0.0),
            (0.016, mid_dy, 0.0),
        ]
        r_thetas = []
        for raw_t in (phi - alpha, phi - 0.25, phi, 0.5 * (phi - alpha), -0.25 if ncy < 0.0 else 0.15):
            clamped = max(-1.05, min(1.05, raw_t))
            if abs(clamped) > 0.06 and all(abs(clamped - prev) >= 0.08 for prev in r_thetas):
                r_thetas.append(clamped)

        r_angled = []
        for theta in r_thetas:
            rct = math.cos(theta)
            rst = math.sin(theta)
            rch = 0.02 * (abs(math.cos(new_cube_yaw - theta)) + abs(math.sin(new_cube_yaw - theta)))
            for margin in (0.024, 0.015):
                px = ncx + (rch + margin) * rct
                py = ncy + (rch + margin) * rst
                cand_x = px - (hook_dx_inner * rct - mid_dy * rst)
                cand_y = py - (hook_dx_inner * rst + mid_dy * rct)
                dist = math.hypot(cand_x - base_x, cand_y - base_y)
                r_angled.append((dist, margin, mid_dy, theta))
        r_angled.sort(key=lambda item: item[0])
        for item in r_angled:
            rehook_cands.append((item[1], item[2], item[3]))
        rehook_cands.append((0.010, mid_dy, 0.0))
        for theta in r_thetas[:2]:
            rehook_cands.append((0.010, mid_dy, theta))
        rehook_cands.append((0.006, mid_dy, 0.0))

        r_lz_opts = []
        for lz in (lift_z, tz + 0.072, tz + 0.055):
            if lz >= tz + 0.052 and all(abs(lz - prev) > 0.008 for prev in r_lz_opts):
                r_lz_opts.append(lz)
        if not r_lz_opts:
            r_lz_opts = [used_lz]

        rehook_ok = False
        for margin, dy_t, theta in rehook_cands:
            rct = math.cos(theta)
            rst = math.sin(theta)
            rch = 0.02 * (abs(math.cos(new_cube_yaw - theta)) + abs(math.sin(new_cube_yaw - theta)))
            px = ncx + (rch + margin) * rct
            py = ncy + (rch + margin) * rst
            cand_x = px - (hook_dx_inner * rct - dy_t * rst)
            cand_y = py - (hook_dx_inner * rst + dy_t * rct)
            ok_lz = False
            act_lz = used_lz
            for lz in r_lz_opts:
                if robot.move([cand_x, cand_y, lz], theta):
                    act_lz = lz
                    ok_lz = True
                    break
                mid_x = max(base_x + 0.28, min(cand_x, 0.5 * (grasp_x + cand_x)))
                if mid_x < cand_x - 0.04:
                    if robot.move([mid_x, cand_y, lz], theta) and robot.move([cand_x, cand_y, lz], theta):
                        act_lz = lz
                        ok_lz = True
                        break
            if ok_lz:
                for dz in (down_z, tz + 0.014, tz + 0.018):
                    if robot.move([cand_x, cand_y, dz], theta):
                        hook_x = cand_x
                        hook_y = cand_y
                        hook_theta = theta
                        hook_dy = dy_t
                        down_z = dz
                        lift_z = act_lz
                        cube_half_t = rch
                        hook_ok = True
                        rehook_ok = True
                        break
                if rehook_ok:
                    break
                robot.move([cand_x, cand_y, act_lz], theta)
        if not rehook_ok:
            break