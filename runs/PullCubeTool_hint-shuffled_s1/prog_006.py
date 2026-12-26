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

    cube_xyz = ctx.get('cube_xyz')
    far_cube = False
    if cube_xyz is not None:
        cx_est, cy_est = float(cube_xyz[0]), float(cube_xyz[1])
        far_cube = math.hypot(cx_est + 0.615, cy_est) > 0.78

    if far_cube:
        dx_opts = (0.025, 0.03, 0.035, 0.04, 0.02, 0.05)
    else:
        dx_opts = (0.03, 0.025, 0.04, 0.05)

    grasp_dx = dx_opts[0]
    grasp_y = ty
    grasp_z = tz
    lift_opts = (tz + 0.075, tz + 0.090, tz + 0.060, tz + 0.105)
    chosen_lift_z = lift_opts[0]
    grasped = False

    robot.open()
    for dx in dx_opts:
        cand_x = tx + dx
        ok_top = False
        for lz in lift_opts:
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                ok_top = True
                break
        if ok_top:
            for gz in (tz, tz + 0.005, tz + 0.010):
                if robot.move([cand_x, grasp_y, gz], 0.0):
                    grasp_dx = dx
                    grasp_z = gz
                    grasped = True
                    break
            if grasped:
                break
            robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)

    if not grasped:
        cand_x = tx + dx_opts[0]
        if robot.move([cand_x, grasp_y, tz], 0.0):
            grasp_dx = dx_opts[0]
            grasp_z = tz

    robot.close()
    cur_z = grasp_z
    for lz in (tz + 0.070, tz + 0.058, tz + 0.085, tz + 0.100):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            chosen_lift_z = lz
            cur_z = lz
            break
        mid_z = 0.5 * (grasp_z + lz)
        if robot.move([tx + grasp_dx, grasp_y, mid_z], 0.0):
            cur_z = mid_z
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                cur_z = lz
                break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_z'] = grasp_z
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.006
    ctx['cur_x'] = tx + grasp_dx
    ctx['cur_y'] = grasp_y
    ctx['cur_z'] = cur_z


def hook(robot, ctx):
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is None:
        cube_res = robot.find_color('blue')
        if cube_res is not None:
            cube_xyz = cube_res[0]
            ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
            ctx['cube_yaw'] = float(cube_res[1])
        else:
            return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = float(ctx['hook_dx_inner'])
    base_hook_dy = float(ctx['hook_dy'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])
    cur = [
        float(ctx.get('cur_x', ctx['tool_xyz'][0] + ctx['grasp_dx'])),
        float(ctx.get('cur_y', ctx['tool_xyz'][1])),
        float(ctx.get('cur_z', lift_z)),
    ]

    def try_move(tx, ty, tz_target, allow_retract):
        if robot.move([tx, ty, tz_target], 0.0):
            cur[0], cur[1], cur[2] = tx, ty, tz_target
            return True
        mx = 0.5 * (cur[0] + tx)
        my = 0.5 * (cur[1] + ty)
        mz = 0.5 * (cur[2] + tz_target)
        if abs(cur[2] - tz_target) > 0.015:
            if robot.move([cur[0], cur[1], tz_target], 0.0):
                cur[2] = tz_target
                if robot.move([tx, ty, tz_target], 0.0):
                    cur[0], cur[1], cur[2] = tx, ty, tz_target
                    return True
        if robot.move([mx, my, tz_target], 0.0):
            cur[0], cur[1], cur[2] = mx, my, tz_target
            if robot.move([tx, ty, tz_target], 0.0):
                cur[0], cur[1], cur[2] = tx, ty, tz_target
                return True
        if robot.move([mx, my, mz], 0.0):
            cur[0], cur[1], cur[2] = mx, my, mz
            if robot.move([tx, ty, tz_target], 0.0):
                cur[0], cur[1], cur[2] = tx, ty, tz_target
                return True
        if allow_retract:
            dist = math.hypot(tx - cur[0], ty - cur[1])
            if dist > 0.10:
                rx = min(cur[0], tx) - 0.04
                ry = 0.5 * (cur[1] + ty)
                waypoints = (
                    (rx, ry),
                    (min(cur[0], tx), ty),
                    (cur[0], ty),
                    (tx, cur[1]),
                )
                for wx, wy in waypoints:
                    if robot.move([wx, wy, tz_target], 0.0):
                        cur[0], cur[1], cur[2] = wx, wy, tz_target
                        if robot.move([tx, ty, tz_target], 0.0):
                            cur[0], cur[1], cur[2] = tx, ty, tz_target
                            return True
                        smx = 0.5 * (cur[0] + tx)
                        smy = 0.5 * (cur[1] + ty)
                        if robot.move([smx, smy, tz_target], 0.0):
                            cur[0], cur[1], cur[2] = smx, smy, tz_target
                            if robot.move([tx, ty, tz_target], 0.0):
                                cur[0], cur[1], cur[2] = tx, ty, tz_target
                                return True
                        break
        return False

    def try_descend(tx, ty, from_z, dz_list):
        for dz in dz_list:
            if robot.move([tx, ty, dz], 0.0):
                cur[0], cur[1], cur[2] = tx, ty, dz
                return dz
            mid_z = 0.5 * (from_z + dz)
            if robot.move([tx, ty, mid_z], 0.0):
                cur[2] = mid_z
                if robot.move([tx, ty, dz], 0.0):
                    cur[0], cur[1], cur[2] = tx, ty, dz
                    return dz
                from_z = mid_z
        return None

    hook_x = None
    hook_y = cy - base_hook_dy
    chosen_dy = base_hook_dy
    chosen_lift_z = lift_z
    chosen_down_z = tz + 0.006

    if cy >= 0.0:
        dy_opts = (base_hook_dy, 0.068, 0.075, 0.056, 0.050, 0.046)
    else:
        dy_opts = (base_hook_dy, 0.056, 0.050, 0.046, 0.068, 0.075)

    lz_opts = (lift_z, tz + 0.068, tz + 0.056, tz + 0.085, tz + 0.100)
    unique_lz = []
    for zval in lz_opts:
        if all(abs(zval - ez) > 0.003 for ez in unique_lz):
            unique_lz.append(zval)

    dz_opts = (tz + 0.006, tz + 0.010, tz + 0.014, tz + 0.018, tz + 0.003)
    margins = (0.028, 0.022, 0.016, 0.010, 0.005)

    fast_x = cx + 0.02 + margins[0] - hook_dx_inner
    fast_y = cy - base_hook_dy
    if robot.move([fast_x, fast_y, unique_lz[0]], 0.0):
        cur[0], cur[1], cur[2] = fast_x, fast_y, unique_lz[0]
        got_dz = try_descend(fast_x, fast_y, unique_lz[0], dz_opts)
        if got_dz is not None:
            hook_x = fast_x
            hook_y = fast_y
            chosen_dy = base_hook_dy
            chosen_lift_z = unique_lz[0]
            chosen_down_z = got_dz

    if hook_x is None:
        for hdy in dy_opts:
            cand_y = cy - hdy
            for margin in margins:
                cand_x = cx + 0.02 + margin - hook_dx_inner
                ok_lift = False
                for lz in unique_lz:
                    if try_move(cand_x, cand_y, lz, True):
                        chosen_lift_z = lz
                        ok_lift = True
                        break
                if ok_lift:
                    got_dz = try_descend(cand_x, cand_y, chosen_lift_z, dz_opts)
                    if got_dz is not None:
                        hook_x = cand_x
                        hook_y = cand_y
                        chosen_dy = hdy
                        chosen_down_z = got_dz
                        break
                    robot.move([cand_x, cand_y, chosen_lift_z], 0.0)
                    cur[2] = chosen_lift_z
            if hook_x is not None:
                break

    if hook_x is None:
        side_dy_opts = (0.0625, 0.068, 0.056, 0.075, 0.052)
        for hdy in side_dy_opts:
            cand_y = cy - hdy
            side_y = cand_y - 0.075
            for margin in (0.028, 0.020, 0.012, 0.006):
                cand_x = cx + 0.02 + margin - hook_dx_inner
                for dz in (tz + 0.008, tz + 0.014, tz + 0.020):
                    if try_move(cand_x, side_y, dz, True):
                        if try_move(cand_x, cand_y, dz, False):
                            hook_x = cand_x
                            hook_y = cand_y
                            chosen_dy = hdy
                            chosen_down_z = dz
                            break
                        if hook_x is not None:
                            break
                if hook_x is not None:
                    break
            if hook_x is not None:
                break

    if hook_x is None:
        hook_x = cx + 0.02 + 0.016 - hook_dx_inner
        hook_y = cy - base_hook_dy
        try_move(hook_x, hook_y, chosen_down_z, True)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['down_z'] = chosen_down_z
    ctx['lift_z'] = chosen_lift_z
    ctx['cur_x'] = hook_x
    ctx['cur_y'] = hook_y
    ctx['cur_z'] = chosen_down_z


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    curr_x = float(ctx['hook_x'])
    curr_y = float(ctx['hook_y'])
    curr_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    tz = float(ctx['tool_xyz'][2])

    prev_cx = float(ctx['cube_xyz'][0]) if ctx.get('cube_xyz') is not None else None
    prev_cy = float(ctx['cube_xyz'][1]) if ctx.get('cube_xyz') is not None else None

    for attempt in range(3):
        est_cy = curr_y + hook_dy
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
        target_x = target_cx + 0.02 - hook_dx_inner
        if target_x > curr_x:
            target_x = curr_x

        step_size = 0.04
        while curr_x - target_x > 0.004:
            nx = max(target_x, curr_x - step_size)
            if robot.move([nx, curr_y, curr_z], 0.0):
                curr_x = nx
                continue
            mx = 0.5 * (curr_x + nx)
            if robot.move([mx, curr_y, curr_z], 0.0):
                curr_x = mx
                continue
            moved_alt = False
            if curr_z < tz + 0.016:
                az = curr_z + 0.006
                if robot.move([nx, curr_y, az], 0.0):
                    curr_x = nx
                    curr_z = az
                    moved_alt = True
                elif robot.move([mx, curr_y, az], 0.0):
                    curr_x = mx
                    curr_z = az
                    moved_alt = True
            if moved_alt:
                continue
            sx = max(target_x, curr_x - 0.015)
            if sx < curr_x - 0.002 and robot.move([sx, curr_y, curr_z], 0.0):
                curr_x = sx
                continue
            break

        est_cx = curr_x + hook_dx_inner - 0.02
        est_cy = curr_y + hook_dy
        est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
        if est_dist >= 0.53 and est_cy < -0.05:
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
        for lz in (lift_z, tz + 0.068, tz + 0.056, curr_z + 0.07, curr_z + 0.05):
            if robot.move([curr_x, curr_y, lz], 0.0):
                park_z = lz
                break

        cleared = False
        for lz in (park_z, park_z + 0.025):
            for dx_clr in (0.0, 0.04):
                for dy_clr in (0.10, 0.07, 0.05):
                    if robot.move([curr_x + dx_clr, curr_y - dy_clr, lz], 0.0):
                        curr_x = curr_x + dx_clr
                        curr_y = curr_y - dy_clr
                        park_z = lz
                        cleared = True
                        break
                if cleared:
                    break
            if cleared:
                break
        curr_z = park_z

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 2:
            break

        barely_moved = (
            prev_cx is not None
            and abs(ncx - prev_cx) < 0.025
            and abs(ncy - prev_cy) < 0.025
        )
        prev_cx = ncx
        prev_cy = ncy

        if barely_moved:
            margins = (0.018, 0.012, 0.008, 0.025)
            dz_opts = (tz + 0.004, tz + 0.008, tz + 0.012, tz + 0.016)
        else:
            margins = (0.028, 0.022, 0.016, 0.010, 0.005)
            dz_opts = (tz + 0.006, tz + 0.010, tz + 0.014, tz + 0.018)

        if ncy >= 0.0:
            re_dy_opts = (0.0625, 0.068, 0.075, 0.056, 0.050)
        else:
            re_dy_opts = (0.0625, 0.056, 0.050, 0.046, 0.068)

        rehooked = False
        for hdy in re_dy_opts:
            cand_y = ncy - hdy
            for margin in margins:
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                ok_lift = False
                for lz in (lift_z, tz + 0.068, tz + 0.056, tz + 0.085):
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        curr_x = cand_x
                        curr_y = cand_y
                        curr_z = lz
                        lift_z = lz
                        ok_lift = True
                        break
                    mid_x = 0.5 * (curr_x + cand_x)
                    mid_y = 0.5 * (curr_y + cand_y)
                    if robot.move([mid_x, mid_y, lz], 0.0):
                        curr_x = mid_x
                        curr_y = mid_y
                        curr_z = lz
                        if robot.move([cand_x, cand_y, lz], 0.0):
                            curr_x = cand_x
                            curr_y = cand_y
                            curr_z = lz
                            lift_z = lz
                            ok_lift = True
                            break
                if ok_lift:
                    for dz in dz_opts:
                        if robot.move([cand_x, cand_y, dz], 0.0):
                            curr_x = cand_x
                            curr_y = cand_y
                            curr_z = dz
                            hook_dy = hdy
                            rehooked = True
                            break
                        mid_z = 0.5 * (curr_z + dz)
                        if robot.move([cand_x, cand_y, mid_z], 0.0):
                            curr_z = mid_z
                            if robot.move([cand_x, cand_y, dz], 0.0):
                                curr_x = cand_x
                                curr_y = cand_y
                                curr_z = dz
                                hook_dy = hdy
                                rehooked = True
                                break
                    if rehooked:
                        break
                    robot.move([cand_x, cand_y, lift_z], 0.0)
                    curr_z = lift_z
            if rehooked:
                break

        if not rehooked:
            for hdy in (0.0625, 0.068, 0.056, 0.075):
                cand_y = ncy - hdy
                side_y = cand_y - 0.075
                for margin in (0.025, 0.016, 0.008):
                    cand_x = ncx + 0.02 + margin - hook_dx_inner
                    for dz in (tz + 0.008, tz + 0.014):
                        if robot.move([cand_x, side_y, dz], 0.0):
                            curr_x, curr_y, curr_z = cand_x, side_y, dz
                            if robot.move([cand_x, cand_y, dz], 0.0):
                                curr_x, curr_y, curr_z = cand_x, cand_y, dz
                                hook_dy = hdy
                                rehooked = True
                                break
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
    ctx['lift_z'] = lift_z
    ctx['down_z'] = curr_z