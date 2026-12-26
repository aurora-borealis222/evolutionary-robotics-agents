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

    handle = top[top[:, 0] < tool_x + 0.14]
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        if hy_max - hy_min > 0.02:
            tool_y = 0.5 * (hy_min + hy_max)
        else:
            y_min = float(np.percentile(top[:, 1], 0.5))
            y_max = float(np.percentile(top[:, 1], 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))
    else:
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
        ctx['cube_xyz'] = None
        ctx['cube_yaw'] = 0.0


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])

    grasp_dx = 0.025
    grasp_y = ty
    grasp_z = tz
    chosen_lift_z = tz + 0.08

    robot.open()
    for dx in (0.025, 0.03, 0.02, 0.035, 0.04, 0.05):
        cand_x = tx + dx
        ok_top = False
        for lz in (tz + 0.08, tz + 0.10, tz + 0.065):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                ok_top = True
                break
        if ok_top:
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                break
            robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)

    robot.close()
    cur_z = grasp_z
    for lz in (chosen_lift_z, tz + 0.075, tz + 0.095, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            chosen_lift_z = lz
            cur_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['hook_yaw'] = 0.0
    ctx['down_z'] = tz + 0.006
    ctx['cur_x'] = tx + grasp_dx
    ctx['cur_y'] = grasp_y
    ctx['cur_z'] = cur_z


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cyaw = float(ctx.get('cube_yaw', 0.0))
    cube_half = 0.02 * (abs(math.cos(cyaw)) + abs(math.sin(cyaw)))
    cube_hx = max(0.02, min(0.0285, cube_half))

    hook_dx_inner = float(ctx['hook_dx_inner'])
    hook_dx_outer = float(ctx['hook_dx_outer'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])
    cur_x = float(ctx.get('cur_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    cur_y = float(ctx.get('cur_y', ctx['tool_xyz'][1]))
    cur_z = float(ctx.get('cur_z', lift_z))

    def move_linear_steps(tx, ty, target_z, yaw, step_size):
        nonlocal cur_x, cur_y, cur_z
        dist = math.hypot(tx - cur_x, ty - cur_y)
        n_steps = max(1, int(math.ceil(dist / step_size)))
        sx0, sy0 = cur_x, cur_y
        for idx in range(1, n_steps + 1):
            frac = float(idx) / float(n_steps)
            ix = sx0 + frac * (tx - sx0)
            iy = sy0 + frac * (ty - sy0)
            if not robot.move([ix, iy, target_z], yaw):
                return False
            cur_x = ix
            cur_y = iy
            cur_z = target_z
        return True

    def try_reach_and_lower(cand_x, cand_y, yaw, lz_list, dz_list, use_waypoints):
        nonlocal cur_x, cur_y, cur_z
        for lz in lz_list:
            ok_lift = False
            if robot.move([cand_x, cand_y, lz], yaw):
                cur_x = cand_x
                cur_y = cand_y
                cur_z = lz
                ok_lift = True
            else:
                if abs(cur_z - lz) > 0.015:
                    if robot.move([cur_x, cur_y, lz], yaw):
                        cur_z = lz
                mid_x = 0.5 * (cur_x + cand_x)
                mid_y = 0.5 * (cur_y + cand_y)
                if robot.move([mid_x, mid_y, lz], yaw):
                    cur_x = mid_x
                    cur_y = mid_y
                    cur_z = lz
                    if robot.move([cand_x, cand_y, lz], yaw):
                        cur_x = cand_x
                        cur_y = cand_y
                        cur_z = lz
                        ok_lift = True
                if not ok_lift and use_waypoints:
                    if move_linear_steps(cand_x, cand_y, lz, yaw, 0.07):
                        ok_lift = True
                if not ok_lift and use_waypoints:
                    if robot.move([cur_x, cand_y, lz], yaw):
                        cur_y = cand_y
                        cur_z = lz
                        if move_linear_steps(cand_x, cand_y, lz, yaw, 0.07):
                            ok_lift = True
                if not ok_lift and use_waypoints:
                    if robot.move([cand_x, cur_y, lz], yaw):
                        cur_x = cand_x
                        cur_z = lz
                        if move_linear_steps(cand_x, cand_y, lz, yaw, 0.07):
                            ok_lift = True
            if ok_lift:
                for dz in dz_list:
                    if robot.move([cand_x, cand_y, dz], yaw):
                        cur_x = cand_x
                        cur_y = cand_y
                        cur_z = dz
                        return lz, dz
                robot.move([cand_x, cand_y, lz], yaw)
                cur_z = lz
        return None

    min_safe_hdy = max(0.050, 0.025 + cube_hx + 0.002)
    if cy > 0.04:
        dy_opts = (0.068, 0.074, 0.0625, 0.056, min_safe_hdy)
    elif cy < -0.04:
        dy_opts = (min_safe_hdy, 0.058, 0.0625, 0.068, 0.074)
    else:
        dy_opts = (0.0625, 0.056, 0.068, min_safe_hdy, 0.074)

    margins = (0.024, 0.018, 0.012, 0.006, 0.002)
    lz_opts = (tz + 0.075, tz + 0.095, tz + 0.060, tz + 0.115)
    dz_opts = (tz + 0.006, tz + 0.010, tz + 0.015, tz + 0.020)

    hook_x = None
    hook_y = cy - dy_opts[0]
    chosen_dy = dy_opts[0]
    chosen_yaw = 0.0
    chosen_lift_z = lift_z
    chosen_down_z = tz + 0.006

    # Phase 1: Standard yaw=0 top-down hook with direct + midpoint approach
    for hdy in dy_opts:
        cand_y = cy - hdy
        for margin in margins:
            cand_x = cx + cube_hx + margin - hook_dx_inner
            res = try_reach_and_lower(cand_x, cand_y, 0.0, lz_opts, dz_opts, False)
            if res is not None:
                chosen_lift_z, chosen_down_z = res
                hook_x = cand_x
                hook_y = cand_y
                chosen_dy = hdy
                chosen_yaw = 0.0
                break
        if hook_x is not None:
            break

    # Phase 2: Multi-step / L-shaped waypoints at yaw=0
    if hook_x is None:
        lz_ext = (tz + 0.070, tz + 0.055, tz + 0.090, tz + 0.110)
        for hdy in (dy_opts[0], 0.0625, min_safe_hdy, 0.074):
            cand_y = cy - hdy
            for margin in (0.020, 0.012, 0.005):
                cand_x = cx + cube_hx + margin - hook_dx_inner
                res = try_reach_and_lower(cand_x, cand_y, 0.0, lz_ext, dz_opts, True)
                if res is not None:
                    chosen_lift_z, chosen_down_z = res
                    hook_x = cand_x
                    hook_y = cand_y
                    chosen_dy = hdy
                    chosen_yaw = 0.0
                    break
            if hook_x is not None:
                break

    # Phase 3: Side-entry at low z (avoids lifting over the cube)
    if hook_x is None:
        safe_x = cx - cube_hx - 0.015 - hook_dx_outer
        side_y = cy - 0.135
        for dz in dz_opts:
            moved_side = False
            if cur_y <= side_y + 0.015:
                if robot.move([cur_x, side_y, dz], 0.0):
                    cur_y = side_y
                    cur_z = dz
                    moved_side = True
            else:
                if robot.move([safe_x, cur_y, cur_z], 0.0):
                    cur_x = safe_x
                    if robot.move([safe_x, side_y, cur_z], 0.0):
                        cur_y = side_y
                        if robot.move([safe_x, side_y, dz], 0.0):
                            cur_z = dz
                            moved_side = True
                if not moved_side:
                    for lz in (tz + 0.075, tz + 0.060):
                        if move_linear_steps(safe_x, side_y, lz, 0.0, 0.08):
                            if robot.move([safe_x, side_y, dz], 0.0):
                                cur_z = dz
                                moved_side = True
                                break
            if not moved_side:
                continue
            for hdy in (min_safe_hdy, 0.0625, 0.068):
                cand_y = cy - hdy
                for margin in (0.020, 0.012, 0.005):
                    cand_x = cx + cube_hx + margin - hook_dx_inner
                    if move_linear_steps(cand_x, side_y, dz, 0.0, 0.06):
                        if move_linear_steps(cand_x, cand_y, dz, 0.0, 0.04):
                            hook_x = cand_x
                            hook_y = cand_y
                            chosen_dy = hdy
                            chosen_yaw = 0.0
                            chosen_down_z = dz
                            break
                if hook_x is not None:
                    break
            if hook_x is not None:
                break

    # Phase 4: Small negative yaw fallback for extended reach
    if hook_x is None:
        yaw_opts = (-0.20, -0.35, -0.48, 0.15)
        yaw_dy_opts = (0.066, 0.074, 0.060)
        lz_yaw = (tz + 0.075, tz + 0.095, tz + 0.060)
        for yw in yaw_opts:
            c_y = math.cos(yw)
            s_y = math.sin(yw)
            for hdy in yaw_dy_opts:
                for margin in (0.020, 0.012, 0.005):
                    wx = cx + (cube_hx + margin) * c_y
                    wy = cy + (cube_hx + margin) * s_y
                    cand_x = wx - (hook_dx_inner * c_y - hdy * s_y)
                    cand_y = wy - (hook_dx_inner * s_y + hdy * c_y)
                    res = try_reach_and_lower(cand_x, cand_y, yw, lz_yaw, dz_opts, True)
                    if res is not None:
                        chosen_lift_z, chosen_down_z = res
                        hook_x = cand_x
                        hook_y = cand_y
                        chosen_dy = hdy
                        chosen_yaw = yw
                        break
                if hook_x is not None:
                    break
            if hook_x is not None:
                break

    if hook_x is None:
        hook_x = cx + cube_hx + 0.014 - hook_dx_inner
        hook_y = cy - dy_opts[0]
        chosen_dy = dy_opts[0]
        chosen_yaw = 0.0
        robot.move([hook_x, hook_y, chosen_down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['hook_yaw'] = chosen_yaw
    ctx['down_z'] = chosen_down_z
    ctx['lift_z'] = chosen_lift_z
    ctx['cur_x'] = cur_x
    ctx['cur_y'] = cur_y
    ctx['cur_z'] = cur_z


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    curr_x = float(ctx['hook_x'])
    curr_y = float(ctx['hook_y'])
    curr_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    tz = float(ctx['tool_xyz'][2])

    prev_cx = float(ctx['cube_xyz'][0]) if ctx.get('cube_xyz') is not None else None
    prev_cy = float(ctx['cube_xyz'][1]) if ctx.get('cube_xyz') is not None else None

    for attempt in range(3):
        c_y = math.cos(hook_yaw)
        s_y = math.sin(hook_yaw)
        lx_c = hook_dx_inner - 0.02
        ly_c = hook_dy
        est_cx = curr_x + lx_c * c_y - ly_c * s_y
        est_cy = curr_y + lx_c * s_y + ly_c * c_y

        dy_base = abs(est_cy - base_y)
        if dy_base < 0.48:
            target_cx = base_x + math.sqrt(0.48 * 0.48 - dy_base * dy_base)
            min_cx = -0.32
        elif dy_base < 0.55:
            target_cx = base_x + math.sqrt(0.56 * 0.56 - dy_base * dy_base)
            min_cx = -0.45
        else:
            target_cx = base_x + 0.12
            min_cx = -0.45
        target_cx = max(target_cx, min_cx)

        pdx = -c_y
        pdy = -s_y
        pull_len = max(0.0, (est_cx - target_cx) / max(0.25, c_y))
        if abs(hook_yaw) < 1e-3:
            target_x = target_cx + 0.02 - hook_dx_inner
            if target_x > curr_x:
                target_x = curr_x
            pull_len = curr_x - target_x

        pulled = 0.0
        step_size = 0.04
        while pull_len - pulled > 0.004:
            step = min(step_size, pull_len - pulled)
            nx = curr_x + step * pdx
            ny = curr_y + step * pdy
            if robot.move([nx, ny, curr_z], hook_yaw):
                curr_x = nx
                curr_y = ny
                pulled += step
                continue
            half_step = 0.5 * step
            mx = curr_x + half_step * pdx
            my = curr_y + half_step * pdy
            if robot.move([mx, my, curr_z], hook_yaw):
                curr_x = mx
                curr_y = my
                pulled += half_step
                continue
            moved_alt = False
            if curr_z < tz + 0.018:
                az = curr_z + 0.006
                if robot.move([nx, ny, az], hook_yaw):
                    curr_x = nx
                    curr_y = ny
                    curr_z = az
                    pulled += step
                    moved_alt = True
                elif robot.move([mx, my, az], hook_yaw):
                    curr_x = mx
                    curr_y = my
                    curr_z = az
                    pulled += half_step
                    moved_alt = True
            if moved_alt:
                continue
            small_step = min(0.015, pull_len - pulled)
            sx = curr_x + small_step * pdx
            sy = curr_y + small_step * pdy
            if small_step > 0.002 and robot.move([sx, sy, curr_z], hook_yaw):
                curr_x = sx
                curr_y = sy
                pulled += small_step
                continue
            break

        est_cx = curr_x + lx_c * c_y - ly_c * s_y
        est_cy = curr_y + lx_c * s_y + ly_c * c_y
        est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
        if abs(hook_yaw) < 1e-3 and est_dist >= 0.53 and est_cy < -0.05:
            needed_dy = min(-est_cy, 0.25)
            target_y = curr_y + 0.0175 + needed_dy
            while target_y - curr_y > 0.004:
                ny = min(target_y, curr_y + 0.03)
                if robot.move([curr_x, ny, curr_z], 0.0):
                    curr_y = ny
                    continue
                my = 0.5 * (curr_y + ny)
                if robot.move([curr_x, my, curr_z], 0.0):
                    curr_y = my
                    continue
                break

        park_z = curr_z
        for lz in (lift_z, tz + 0.075, curr_z + 0.06, curr_z + 0.045):
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                park_z = lz
                break

        cleared = False
        clr_dx = s_y
        clr_dy = -c_y
        for lz in (park_z, park_z + 0.025):
            for dy_clr in (0.10, 0.07):
                tx = curr_x + dy_clr * clr_dx
                ty = curr_y + dy_clr * clr_dy
                if robot.move([tx, ty, lz], hook_yaw):
                    curr_x = tx
                    curr_y = ty
                    park_z = lz
                    cleared = True
                    break
            if cleared:
                break
        curr_z = park_z

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 2:
            break

        nc_half = 0.02 * (abs(math.cos(float(new_cube_yaw))) + abs(math.sin(float(new_cube_yaw))))
        nc_hx = max(0.02, min(0.0285, nc_half))

        barely_moved = (
            prev_cx is not None
            and abs(ncx - prev_cx) < 0.025
            and abs(ncy - prev_cy) < 0.025
        )
        prev_cx = ncx
        prev_cy = ncy

        if barely_moved:
            margins = (0.016, 0.010, 0.005, 0.024)
            dz_opts = (tz + 0.004, tz + 0.008, tz + 0.012, tz + 0.018)
        else:
            margins = (0.024, 0.018, 0.012, 0.006, 0.002)
            dz_opts = (tz + 0.006, tz + 0.010, tz + 0.015, tz + 0.020)

        rehooked = False
        min_safe_hdy = max(0.050, 0.025 + nc_hx + 0.002)
        if ncy > 0.04:
            dy_opts = (0.068, 0.074, 0.0625, 0.056, min_safe_hdy)
        elif ncy < -0.04:
            dy_opts = (min_safe_hdy, 0.058, 0.0625, 0.068, 0.074)
        else:
            dy_opts = (0.0625, 0.056, 0.068, min_safe_hdy, 0.074)

        for yw in (0.0, -0.20, -0.35):
            yc = math.cos(yw)
            ys = math.sin(yw)
            hdy_list = dy_opts if abs(yw) < 1e-3 else (0.066, 0.074, 0.060)
            for hdy in hdy_list:
                for margin in margins:
                    wx = ncx + (nc_hx + margin) * yc
                    wy = ncy + (nc_hx + margin) * ys
                    cand_x = wx - (hook_dx_inner * yc - hdy * ys)
                    cand_y = wy - (hook_dx_inner * ys + hdy * yc)
                    ok_lift = False
                    for lz in (tz + 0.075, lift_z, tz + 0.095, tz + 0.060):
                        if robot.move([cand_x, cand_y, lz], yw):
                            curr_x = cand_x
                            curr_y = cand_y
                            curr_z = lz
                            lift_z = lz
                            ok_lift = True
                            break
                        mid_x = 0.5 * (curr_x + cand_x)
                        mid_y = 0.5 * (curr_y + cand_y)
                        if robot.move([mid_x, mid_y, lz], yw):
                            curr_x = mid_x
                            curr_y = mid_y
                            curr_z = lz
                            if robot.move([cand_x, cand_y, lz], yw):
                                curr_x = cand_x
                                curr_y = cand_y
                                curr_z = lz
                                lift_z = lz
                                ok_lift = True
                                break
                    if ok_lift:
                        for dz in dz_opts:
                            if robot.move([cand_x, cand_y, dz], yw):
                                curr_x = cand_x
                                curr_y = cand_y
                                curr_z = dz
                                hook_dy = hdy
                                hook_yaw = yw
                                rehooked = True
                                break
                        if rehooked:
                            break
                        robot.move([cand_x, cand_y, lift_z], yw)
                        curr_z = lift_z
                if rehooked:
                    break
            if rehooked:
                break
        if not rehooked:
            break

    ctx['cur_x'] = curr_x
    ctx['cur_y'] = curr_y
    ctx['cur_z'] = curr_z
    ctx['hook_dy'] = hook_dy
    ctx['hook_yaw'] = hook_yaw
    ctx['lift_z'] = lift_z
    ctx['down_z'] = curr_z