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

    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is not None:
        dist_cube = math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y)
    else:
        dist_cube = 0.0

    if dist_cube > 0.72:
        dx_opts = (0.025, 0.03, 0.02, 0.04, 0.05)
    else:
        dx_opts = (0.03, 0.025, 0.04, 0.02, 0.05)

    grasp_dx = dx_opts[0]
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10
    chosen_lift_z = lift_z
    grasped = False

    robot.open()
    for dx in dx_opts:
        cand_x = tx + dx
        ok_top = False
        for lz in (lift_z, tz + 0.14, tz + 0.08):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                ok_top = True
                break
        if ok_top:
            for gz in (grasp_z, grasp_z + 0.005, grasp_z + 0.010):
                if robot.move([cand_x, grasp_y, gz], 0.0):
                    grasp_dx = dx
                    grasp_z = gz
                    grasped = True
                    break
            if grasped:
                break
            robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)

    robot.close()
    cur_z = grasp_z
    for lz in (chosen_lift_z, tz + 0.10, tz + 0.14, tz + 0.08, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            chosen_lift_z = lz
            cur_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.006
    ctx['cur_x'] = tx + grasp_dx
    ctx['cur_y'] = grasp_y
    ctx['cur_z'] = cur_z
    ctx['cur_yaw'] = 0.0
    ctx['hook_yaw'] = 0.0


def hook(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = float(ctx['hook_dx_inner'])
    base_hook_dy = float(ctx['hook_dy'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])
    cur_x = float(ctx.get('cur_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    cur_y = float(ctx.get('cur_y', ctx['tool_xyz'][1]))
    cur_z = float(ctx.get('cur_z', lift_z))
    cur_yaw = float(ctx.get('cur_yaw', 0.0))

    theta_cube = math.atan2(cy - base_y, cx - base_x)
    raw_yaws = (
        0.0,
        theta_cube,
        theta_cube - 0.20,
        theta_cube + 0.18,
        theta_cube - 0.42,
        -0.30,
        0.30,
        -0.55,
    )
    yaw_opts = []
    for yw in raw_yaws:
        if all(abs(yw - prev) > 0.08 for prev in yaw_opts):
            yaw_opts.append(yw)

    lz_opts = []
    for lz in (lift_z, tz + 0.14, tz + 0.18, tz + 0.08):
        if all(abs(lz - prev) > 0.015 for prev in lz_opts):
            lz_opts.append(lz)

    dz_opts = (tz + 0.006, tz + 0.012, tz + 0.018, tz + 0.024)
    margins = (0.028, 0.020, 0.012, 0.005)

    hook_x = None
    hook_y = cy - base_hook_dy
    chosen_dy = base_hook_dy
    chosen_yaw = 0.0
    chosen_lift_z = lift_z
    chosen_down_z = tz + 0.006

    def move_to_lift(tx, ty, lz, yaw):
        nonlocal cur_x, cur_y, cur_z, cur_yaw
        if robot.move([tx, ty, lz], yaw):
            cur_x, cur_y, cur_z, cur_yaw = tx, ty, lz, yaw
            return True
        if abs(yaw - cur_yaw) > 0.05:
            if robot.move([cur_x, cur_y, lz], yaw):
                cur_z, cur_yaw = lz, yaw
                if robot.move([tx, ty, lz], yaw):
                    cur_x, cur_y, cur_z, cur_yaw = tx, ty, lz, yaw
                    return True
        dist_xy = math.hypot(tx - cur_x, ty - cur_y)
        if dist_xy > 0.12:
            mid_x = 0.5 * (cur_x + tx)
            mid_y = 0.5 * (cur_y + ty)
            if robot.move([mid_x, mid_y, lz], yaw):
                cur_x, cur_y, cur_z, cur_yaw = mid_x, mid_y, lz, yaw
                if robot.move([tx, ty, lz], yaw):
                    cur_x, cur_y, cur_z, cur_yaw = tx, ty, lz, yaw
                    return True
        return False

    def lower_to(tx, ty, dz, yaw):
        nonlocal cur_x, cur_y, cur_z, cur_yaw
        if robot.move([tx, ty, dz], yaw):
            cur_x, cur_y, cur_z, cur_yaw = tx, ty, dz, yaw
            return True
        if cur_z - dz > 0.07:
            mid_z = 0.5 * (cur_z + dz)
            if robot.move([tx, ty, mid_z], yaw):
                cur_z = mid_z
                if robot.move([tx, ty, dz], yaw):
                    cur_x, cur_y, cur_z, cur_yaw = tx, ty, dz, yaw
                    return True
        return False

    for yaw in yaw_opts:
        cyaw = math.cos(yaw)
        syaw = math.sin(yaw)
        cube_half = 0.02 * (abs(cyaw) + abs(syaw))
        min_hdy = 0.025 + cube_half + 0.002
        max_hdy = 0.10 - 0.018

        if cy > 0.05:
            raw_dy = (base_hook_dy, 0.070, 0.078, 0.056, 0.049)
        elif cy < -0.05:
            raw_dy = (base_hook_dy, 0.056, 0.049, 0.070)
        else:
            raw_dy = (base_hook_dy, 0.056, 0.068, 0.050)

        dy_opts = []
        for hdy in raw_dy:
            clamped = max(min_hdy, min(max_hdy, hdy))
            if all(abs(clamped - prev) > 0.003 for prev in dy_opts):
                dy_opts.append(clamped)

        for hdy in dy_opts:
            for margin in margins:
                reach_offset = hook_dx_inner - (cube_half + margin)
                cand_x = cx - reach_offset * cyaw + hdy * syaw
                cand_y = cy - reach_offset * syaw - hdy * cyaw

                ok_lift = False
                used_lz = lift_z
                for lz in lz_opts:
                    if move_to_lift(cand_x, cand_y, lz, yaw):
                        ok_lift = True
                        used_lz = lz
                        break
                if not ok_lift:
                    continue

                ok_down = False
                for dz in dz_opts:
                    if lower_to(cand_x, cand_y, dz, yaw):
                        hook_x = cand_x
                        hook_y = cand_y
                        chosen_dy = hdy
                        chosen_yaw = yaw
                        chosen_lift_z = used_lz
                        chosen_down_z = dz
                        ok_down = True
                        break
                if ok_down:
                    break
                if cur_z < used_lz - 0.01:
                    if robot.move([cand_x, cand_y, used_lz], yaw):
                        cur_z = used_lz
            if hook_x is not None:
                break
        if hook_x is not None:
            break

    if hook_x is None:
        hook_x = cx + 0.02 + 0.012 - hook_dx_inner
        hook_y = cy - base_hook_dy
        chosen_yaw = 0.0
        robot.move([hook_x, hook_y, chosen_down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['hook_yaw'] = chosen_yaw
    ctx['down_z'] = chosen_down_z
    ctx['lift_z'] = chosen_lift_z
    ctx['cur_x'] = hook_x
    ctx['cur_y'] = hook_y
    ctx['cur_z'] = chosen_down_z
    ctx['cur_yaw'] = chosen_yaw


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
        ux = math.cos(hook_yaw)
        uy = math.sin(hook_yaw)
        vx = -uy
        vy = ux

        est_cx = curr_x + (hook_dx_inner - 0.02) * ux + hook_dy * vx
        est_cy = curr_y + (hook_dx_inner - 0.02) * uy + hook_dy * vy
        rx = est_cx - base_x
        ry = est_cy - base_y
        proj = rx * ux + ry * uy
        perp = rx * vx + ry * vy

        if abs(perp) < 0.48:
            s_target = proj - math.sqrt(0.48 * 0.48 - perp * perp)
            if abs(hook_yaw) < 0.08:
                max_s = est_cx - (-0.32)
                s_target = min(s_target, max_s)
        elif abs(perp) < 0.56:
            s_target = proj - math.sqrt(0.56 * 0.56 - perp * perp)
        else:
            s_target = proj - 0.15

        tcp_rx = curr_x - base_x
        tcp_ry = curr_y - base_y
        tcp_proj = tcp_rx * ux + tcp_ry * uy
        max_pull = max(0.0, tcp_proj - 0.25)
        s_target = max(0.0, min(s_target, max_pull, 0.55))

        pulled = 0.0
        step_size = 0.04
        while s_target - pulled > 0.004:
            step = min(step_size, s_target - pulled)
            nx = curr_x - step * ux
            ny = curr_y - step * uy
            if robot.move([nx, ny, curr_z], hook_yaw):
                curr_x, curr_y = nx, ny
                pulled += step
                continue
            half_step = 0.5 * step
            mx = curr_x - half_step * ux
            my = curr_y - half_step * uy
            if robot.move([mx, my, curr_z], hook_yaw):
                curr_x, curr_y = mx, my
                pulled += half_step
                continue
            moved_alt = False
            if curr_z < tz + 0.020:
                az = curr_z + 0.006
                if robot.move([nx, ny, az], hook_yaw):
                    curr_x, curr_y, curr_z = nx, ny, az
                    pulled += step
                    moved_alt = True
                elif robot.move([mx, my, az], hook_yaw):
                    curr_x, curr_y, curr_z = mx, my, az
                    pulled += half_step
                    moved_alt = True
            if moved_alt:
                continue
            small_step = min(0.015, s_target - pulled)
            if small_step > 0.002:
                sx = curr_x - small_step * ux
                sy = curr_y - small_step * uy
                if robot.move([sx, sy, curr_z], hook_yaw):
                    curr_x, curr_y = sx, sy
                    pulled += small_step
                    continue
            break

        est_cx = curr_x + (hook_dx_inner - 0.02) * ux + hook_dy * vx
        est_cy = curr_y + (hook_dx_inner - 0.02) * uy + hook_dy * vy
        est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
        if abs(hook_yaw) < 0.15 and est_dist >= 0.53 and est_cy < -0.05:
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

        park_z = curr_z
        for lz in (lift_z, curr_z + 0.07, tz + 0.14, curr_z + 0.05):
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                park_z = lz
                break

        cleared = False
        for lz in (park_z, park_z + 0.03):
            for dy_clr in (0.10, 0.07):
                cx_clr = curr_x - dy_clr * vx
                cy_clr = curr_y - dy_clr * vy
                if robot.move([cx_clr, cy_clr, lz], hook_yaw):
                    curr_x, curr_y = cx_clr, cy_clr
                    park_z = lz
                    cleared = True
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
            margins = (0.018, 0.012, 0.006, 0.025)
            dz_opts = (tz + 0.004, tz + 0.010, tz + 0.016, tz + 0.022)
        else:
            margins = (0.028, 0.020, 0.012, 0.005)
            dz_opts = (tz + 0.006, tz + 0.012, tz + 0.018, tz + 0.024)

        theta_cube = math.atan2(ncy - base_y, ncx - base_x)
        rehook_yaws = []
        for yw in (0.0, theta_cube, theta_cube - 0.20, theta_cube + 0.18, theta_cube - 0.42):
            if all(abs(yw - prev) > 0.08 for prev in rehook_yaws):
                rehook_yaws.append(yw)

        lz_opts = []
        for lz in (lift_z, tz + 0.14, tz + 0.18, tz + 0.08):
            if all(abs(lz - prev) > 0.015 for prev in lz_opts):
                lz_opts.append(lz)

        rehooked = False
        for yw in rehook_yaws:
            cyaw = math.cos(yw)
            syaw = math.sin(yw)
            cube_half = 0.02 * (abs(cyaw) + abs(syaw))
            min_hdy = 0.025 + cube_half + 0.002
            max_hdy = 0.10 - 0.018
            for raw_hdy in (0.0625, 0.056, 0.068, 0.050):
                hdy = max(min_hdy, min(max_hdy, raw_hdy))
                for margin in margins:
                    reach_offset = hook_dx_inner - (cube_half + margin)
                    cand_x = ncx - reach_offset * cyaw + hdy * syaw
                    cand_y = ncy - reach_offset * syaw - hdy * cyaw
                    ok_lift = False
                    used_lz = lift_z
                    for lz in lz_opts:
                        if robot.move([cand_x, cand_y, lz], yw):
                            curr_x, curr_y, curr_z = cand_x, cand_y, lz
                            hook_yaw = yw
                            used_lz = lz
                            lift_z = lz
                            ok_lift = True
                            break
                        if abs(yw - hook_yaw) > 0.05 and robot.move([curr_x, curr_y, lz], yw):
                            curr_z = lz
                            hook_yaw = yw
                            if robot.move([cand_x, cand_y, lz], yw):
                                curr_x, curr_y, curr_z = cand_x, cand_y, lz
                                used_lz = lz
                                lift_z = lz
                                ok_lift = True
                                break
                        mid_x = 0.5 * (curr_x + cand_x)
                        mid_y = 0.5 * (curr_y + cand_y)
                        if robot.move([mid_x, mid_y, lz], yw):
                            curr_x, curr_y, curr_z = mid_x, mid_y, lz
                            hook_yaw = yw
                            if robot.move([cand_x, cand_y, lz], yw):
                                curr_x, curr_y, curr_z = cand_x, cand_y, lz
                                used_lz = lz
                                lift_z = lz
                                ok_lift = True
                                break
                    if ok_lift:
                        for dz in dz_opts:
                            if robot.move([cand_x, cand_y, dz], yw):
                                curr_x, curr_y, curr_z = cand_x, cand_y, dz
                                hook_dy = hdy
                                hook_yaw = yw
                                rehooked = True
                                break
                        if rehooked:
                            break
                        if robot.move([cand_x, cand_y, used_lz], yw):
                            curr_z = used_lz
                if rehooked:
                    break
            if rehooked:
                break
        if not rehooked:
            break

    ctx['cur_x'] = curr_x
    ctx['cur_y'] = curr_y
    ctx['cur_z'] = curr_z
    ctx['cur_yaw'] = hook_yaw
    ctx['hook_dy'] = hook_dy
    ctx['hook_yaw'] = hook_yaw
    ctx['lift_z'] = lift_z
    ctx['down_z'] = curr_z