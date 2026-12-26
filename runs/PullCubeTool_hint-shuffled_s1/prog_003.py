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

    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10
    chosen_lift_z = lift_z

    robot.open()
    grasped = False
    for dx in (0.03, 0.025, 0.04, 0.05):
        cand_x = tx + dx
        ok_top = False
        for lz in (lift_z, tz + 0.08, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                ok_top = True
                break
        if ok_top:
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                grasped = True
                break
            mid_z = 0.5 * (chosen_lift_z + grasp_z)
            if robot.move([cand_x, grasp_y, mid_z], 0.0):
                if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                    grasp_dx = dx
                    grasped = True
                    break
            robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)
        if grasped:
            break

    robot.close()
    cur_z = grasp_z
    for lz in (chosen_lift_z, tz + 0.08, tz + 0.065):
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

    hook_dx_inner = float(ctx['hook_dx_inner'])
    base_hook_dy = float(ctx['hook_dy'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])
    cur_x = float(ctx.get('cur_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    cur_y = float(ctx.get('cur_y', ctx['tool_xyz'][1]))
    cur_z = float(ctx.get('cur_z', lift_z))
    cur_yaw = float(ctx.get('hook_yaw', 0.0))

    def move_step(cx0, cy0, cz0, cyaw0, tx, ty, tz1, tyaw1, max_step=0.07):
        if robot.move([tx, ty, tz1], tyaw1):
            return True, tx, ty, tz1, tyaw1
        dist = math.sqrt((tx - cx0) ** 2 + (ty - cy0) ** 2 + (tz1 - cz0) ** 2)
        dyaw = abs(tyaw1 - cyaw0)
        steps = int(math.ceil(max(dist / max_step, dyaw / 0.2)))
        if steps < 2:
            steps = 2
        if steps > 6:
            steps = 6
        px, py, pz, pyaw = cx0, cy0, cz0, cyaw0
        for i in range(1, steps + 1):
            t = float(i) / float(steps)
            nx = cx0 + t * (tx - cx0)
            ny = cy0 + t * (ty - cy0)
            nz = cz0 + t * (tz1 - cz0)
            nyaw = cyaw0 + t * (tyaw1 - cyaw0)
            if robot.move([nx, ny, nz], nyaw):
                px, py, pz, pyaw = nx, ny, nz, nyaw
            else:
                mx = 0.5 * (px + nx)
                my = 0.5 * (py + ny)
                mz = 0.5 * (pz + nz)
                myaw = 0.5 * (pyaw + nyaw)
                if robot.move([mx, my, mz], myaw):
                    px, py, pz, pyaw = mx, my, mz, myaw
                    if robot.move([nx, ny, nz], nyaw):
                        px, py, pz, pyaw = nx, ny, nz, nyaw
                        continue
                return False, px, py, pz, pyaw
        return True, px, py, pz, pyaw

    def calc_cand(hdy, margin, th):
        ct = math.cos(th)
        st = math.sin(th)
        rot_x = hook_dx_inner * ct - hdy * st
        rot_y = hook_dx_inner * st + hdy * ct
        gx = cx + (0.02 + margin) * ct - rot_x
        gy = cy + (0.02 + margin) * st - rot_y
        return gx, gy

    hook_x = None
    hook_y = cy - base_hook_dy
    chosen_dy = base_hook_dy
    chosen_yaw = 0.0
    chosen_lift_z = lift_z
    chosen_down_z = tz + 0.006

    if cy < -0.02:
        dy_opts = (base_hook_dy, 0.056, 0.050, 0.068)
        dy_opts_ext = (0.048, 0.054, 0.0625, 0.072)
        yaw_opts = (-0.25, -0.40, -0.15, 0.15)
    elif cy > 0.02:
        dy_opts = (base_hook_dy, 0.068, 0.074, 0.056)
        dy_opts_ext = (0.078, 0.072, 0.0625, 0.052)
        yaw_opts = (-0.20, 0.20, -0.35)
    else:
        dy_opts = (base_hook_dy, 0.056, 0.068, 0.050)
        dy_opts_ext = (0.050, 0.0625, 0.074)
        yaw_opts = (-0.25, 0.20)

    lz_opts = (lift_z, tz + 0.08, tz + 0.06)
    dz_opts = (tz + 0.006, tz + 0.010, tz + 0.016, tz + 0.022)
    margins = (0.032, 0.024, 0.016, 0.008)

    for hdy in dy_opts:
        for margin in margins:
            cand_x, cand_y = calc_cand(hdy, margin, 0.0)
            ok_lift = False
            for lz in lz_opts:
                if robot.move([cand_x, cand_y, lz], 0.0):
                    cur_x, cur_y, cur_z, cur_yaw = cand_x, cand_y, lz, 0.0
                    chosen_lift_z = lz
                    ok_lift = True
                    break
                mid_x = 0.5 * (cur_x + cand_x)
                mid_y = 0.5 * (cur_y + cand_y)
                if robot.move([mid_x, mid_y, lz], 0.0):
                    cur_x, cur_y, cur_z, cur_yaw = mid_x, mid_y, lz, 0.0
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        cur_x, cur_y, cur_z, cur_yaw = cand_x, cand_y, lz, 0.0
                        chosen_lift_z = lz
                        ok_lift = True
                        break
            if ok_lift:
                ok_down = False
                for dz in dz_opts:
                    if robot.move([cand_x, cand_y, dz], 0.0):
                        hook_x, hook_y = cand_x, cand_y
                        chosen_dy = hdy
                        chosen_yaw = 0.0
                        chosen_down_z = dz
                        cur_z = dz
                        ok_down = True
                        break
                    mid_z = 0.5 * (chosen_lift_z + dz)
                    if robot.move([cand_x, cand_y, mid_z], 0.0):
                        cur_z = mid_z
                        if robot.move([cand_x, cand_y, dz], 0.0):
                            hook_x, hook_y = cand_x, cand_y
                            chosen_dy = hdy
                            chosen_yaw = 0.0
                            chosen_down_z = dz
                            cur_z = dz
                            ok_down = True
                            break
                if ok_down:
                    break
                if robot.move([cand_x, cand_y, chosen_lift_z], 0.0):
                    cur_z = chosen_lift_z
        if hook_x is not None:
            break

    if hook_x is None:
        safe_x_opts = (-0.25, -0.32, min(cur_x, -0.18))
        lz_ext = (lift_z, tz + 0.08, tz + 0.06, tz + 0.12)
        for sx in safe_x_opts:
            for lz in lz_ext:
                ok_s, cur_x, cur_y, cur_z, cur_yaw = move_step(
                    cur_x, cur_y, cur_z, cur_yaw, sx, cur_y, lz, 0.0, 0.08
                )
                if not ok_s:
                    continue
                for hdy in dy_opts_ext:
                    cand_x, cand_y = calc_cand(hdy, 0.026, 0.0)
                    ok_y, cur_x, cur_y, cur_z, cur_yaw = move_step(
                        cur_x, cur_y, cur_z, cur_yaw, cur_x, cand_y, lz, 0.0, 0.08
                    )
                    if not ok_y:
                        continue
                    for margin in (0.032, 0.026, 0.018, 0.010, 0.005):
                        cand_x, cand_y = calc_cand(hdy, margin, 0.0)
                        ok_x, cur_x, cur_y, cur_z, cur_yaw = move_step(
                            cur_x, cur_y, cur_z, cur_yaw, cand_x, cand_y, lz, 0.0, 0.07
                        )
                        if ok_x:
                            for dz in dz_opts:
                                ok_d, cur_x, cur_y, cur_z, cur_yaw = move_step(
                                    cur_x, cur_y, cur_z, cur_yaw, cand_x, cand_y, dz, 0.0, 0.05
                                )
                                if ok_d:
                                    hook_x, hook_y = cand_x, cand_y
                                    chosen_dy = hdy
                                    chosen_yaw = 0.0
                                    chosen_lift_z = lz
                                    chosen_down_z = dz
                                    break
                            if hook_x is not None:
                                break
                            ok_up, cur_x, cur_y, cur_z, cur_yaw = move_step(
                                cur_x, cur_y, cur_z, cur_yaw, cand_x, cand_y, lz, 0.0, 0.05
                            )
                    if hook_x is not None:
                        break
                if hook_x is not None:
                    break
            if hook_x is not None:
                break

    if hook_x is None:
        safe_x = -0.25
        for lz in (lift_z, tz + 0.08, tz + 0.06):
            ok_s, cur_x, cur_y, cur_z, cur_yaw = move_step(
                cur_x, cur_y, cur_z, cur_yaw, safe_x, cur_y, lz, cur_yaw, 0.08
            )
            if not ok_s:
                continue
            for th in yaw_opts:
                ok_r, cur_x, cur_y, cur_z, cur_yaw = move_step(
                    cur_x, cur_y, cur_z, cur_yaw, cur_x, cur_y, lz, th, 0.07
                )
                if not ok_r:
                    continue
                for hdy in dy_opts:
                    cand_x0, cand_y0 = calc_cand(hdy, 0.028, th)
                    ok_y, cur_x, cur_y, cur_z, cur_yaw = move_step(
                        cur_x, cur_y, cur_z, cur_yaw, safe_x, cand_y0, lz, th, 0.08
                    )
                    if not ok_y:
                        continue
                    for margin in (0.032, 0.024, 0.016, 0.008):
                        cand_x, cand_y = calc_cand(hdy, margin, th)
                        ok_x, cur_x, cur_y, cur_z, cur_yaw = move_step(
                            cur_x, cur_y, cur_z, cur_yaw, cand_x, cand_y, lz, th, 0.06
                        )
                        if ok_x:
                            for dz in dz_opts:
                                ok_d, cur_x, cur_y, cur_z, cur_yaw = move_step(
                                    cur_x, cur_y, cur_z, cur_yaw, cand_x, cand_y, dz, th, 0.05
                                )
                                if ok_d:
                                    hook_x, hook_y = cand_x, cand_y
                                    chosen_dy = hdy
                                    chosen_yaw = th
                                    chosen_lift_z = lz
                                    chosen_down_z = dz
                                    break
                            if hook_x is not None:
                                break
                            ok_up, cur_x, cur_y, cur_z, cur_yaw = move_step(
                                cur_x, cur_y, cur_z, cur_yaw, cand_x, cand_y, lz, th, 0.05
                            )
                    if hook_x is not None:
                        break
                if hook_x is not None:
                    break
            if hook_x is not None:
                break

    if hook_x is None:
        hook_x, hook_y = calc_cand(base_hook_dy, 0.016, 0.0)
        ok_f, cur_x, cur_y, cur_z, cur_yaw = move_step(
            cur_x, cur_y, cur_z, cur_yaw, hook_x, hook_y, chosen_down_z, 0.0, 0.07
        )
        chosen_yaw = cur_yaw

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['hook_yaw'] = chosen_yaw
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
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    tz = float(ctx['tool_xyz'][2])

    prev_cx = float(ctx['cube_xyz'][0]) if ctx.get('cube_xyz') is not None else None
    prev_cy = float(ctx['cube_xyz'][1]) if ctx.get('cube_xyz') is not None else None

    for attempt in range(3):
        ct = math.cos(hook_yaw)
        st = math.sin(hook_yaw)
        if abs(hook_yaw) < 0.05:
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
                if robot.move([nx, curr_y, curr_z], hook_yaw):
                    curr_x = nx
                    continue
                mx = 0.5 * (curr_x + nx)
                if robot.move([mx, curr_y, curr_z], hook_yaw):
                    curr_x = mx
                    continue
                moved_alt = False
                if curr_z < tz + 0.015:
                    az = curr_z + 0.006
                    if robot.move([nx, curr_y, az], hook_yaw):
                        curr_x = nx
                        curr_z = az
                        moved_alt = True
                    elif robot.move([mx, curr_y, az], hook_yaw):
                        curr_x = mx
                        curr_z = az
                        moved_alt = True
                if moved_alt:
                    continue
                sx = max(target_x, curr_x - 0.015)
                if sx < curr_x - 0.002 and robot.move([sx, curr_y, curr_z], hook_yaw):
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
                    if robot.move([curr_x, ny, curr_z], hook_yaw):
                        curr_y = ny
                        continue
                    my = 0.5 * (curr_y + ny)
                    if robot.move([curr_x, my, curr_z], hook_yaw):
                        curr_y = my
                        continue
                    break
        else:
            rx_c = hook_dx_inner - 0.02
            ry_c = hook_dy
            pull_dx = -ct
            pull_dy = -st
            step_size = 0.04
            for s in range(12):
                est_cx = curr_x + rx_c * ct - ry_c * st
                est_cy = curr_y + rx_c * st + ry_c * ct
                est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
                if est_dist < 0.48 or est_cx <= -0.32 or curr_x <= base_x + 0.25:
                    break
                nx = curr_x + step_size * pull_dx
                ny = curr_y + step_size * pull_dy
                if robot.move([nx, ny, curr_z], hook_yaw):
                    curr_x, curr_y = nx, ny
                    continue
                mx = 0.5 * (curr_x + nx)
                my = 0.5 * (curr_y + ny)
                if robot.move([mx, my, curr_z], hook_yaw):
                    curr_x, curr_y = mx, my
                    continue
                moved_alt = False
                if curr_z < tz + 0.015:
                    az = curr_z + 0.006
                    if robot.move([nx, ny, az], hook_yaw):
                        curr_x, curr_y, curr_z = nx, ny, az
                        moved_alt = True
                    elif robot.move([mx, my, az], hook_yaw):
                        curr_x, curr_y, curr_z = mx, my, az
                        moved_alt = True
                if not moved_alt:
                    break

        park_z = curr_z
        for lz in (lift_z, curr_z + 0.07, curr_z + 0.05):
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                park_z = lz
                break

        clr_ux = st
        clr_uy = -ct
        cleared = False
        for lz in (park_z, park_z + 0.03):
            for d_clr in (0.10, 0.07):
                cx_t = curr_x + d_clr * clr_ux
                cy_t = curr_y + d_clr * clr_uy
                if robot.move([cx_t, cy_t, lz], hook_yaw):
                    curr_x = cx_t
                    curr_y = cy_t
                    park_z = lz
                    cleared = True
                    break
            if cleared:
                break
        curr_z = park_z

        if abs(hook_yaw) > 1e-4:
            if robot.move([curr_x, curr_y, curr_z], 0.0):
                hook_yaw = 0.0
            else:
                half_yaw = 0.5 * hook_yaw
                if robot.move([curr_x, curr_y, curr_z], half_yaw):
                    hook_yaw = half_yaw
                    if robot.move([curr_x, curr_y, curr_z], 0.0):
                        hook_yaw = 0.0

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
            margins = (0.018, 0.012, 0.008, 0.028)
            dz_opts = (tz + 0.004, tz + 0.008, tz + 0.012)
        else:
            margins = (0.032, 0.024, 0.016, 0.010, 0.005)
            dz_opts = (tz + 0.006, tz + 0.010, tz + 0.014)

        rehooked = False
        for hdy in (0.0625, 0.056, 0.068, 0.050):
            cand_y = ncy - hdy
            for margin in margins:
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                ok_lift = False
                for lz in (lift_z, tz + 0.08, tz + 0.06):
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        curr_x, curr_y, curr_z = cand_x, cand_y, lz
                        hook_yaw = 0.0
                        lift_z = lz
                        ok_lift = True
                        break
                    mid_x = 0.5 * (curr_x + cand_x)
                    mid_y = 0.5 * (curr_y + cand_y)
                    if robot.move([mid_x, mid_y, lz], 0.0):
                        curr_x, curr_y, curr_z = mid_x, mid_y, lz
                        hook_yaw = 0.0
                        if robot.move([cand_x, cand_y, lz], 0.0):
                            curr_x, curr_y, curr_z = cand_x, cand_y, lz
                            lift_z = lz
                            ok_lift = True
                            break
                if ok_lift:
                    for dz in dz_opts:
                        if robot.move([cand_x, cand_y, dz], 0.0):
                            curr_x, curr_y, curr_z = cand_x, cand_y, dz
                            hook_dy = hdy
                            hook_yaw = 0.0
                            rehooked = True
                            break
                    if rehooked:
                        break
                    robot.move([cand_x, cand_y, lift_z], 0.0)
                    curr_z = lift_z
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