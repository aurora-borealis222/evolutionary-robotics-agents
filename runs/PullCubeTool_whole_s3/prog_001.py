def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 5:
        res = robot.find_color('red')
        if res is not None:
            ctx['tool_xyz'] = np.array(res[0], dtype=float)
        else:
            ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
    else:
        z_top = float(np.percentile(pts[:, 2], 98))
        top = pts[pts[:, 2] >= z_top - 0.012]
        if len(top) < 20:
            top = pts[pts[:, 2] >= z_top - 0.020]
        if len(top) < 10:
            top = pts

        x_min = float(np.percentile(top[:, 0], 0.5))
        x_max = float(np.percentile(top[:, 0], 99.5))
        tool_x = 0.5 * (x_min + (x_max - 0.2))

        handle = top[top[:, 0] < tool_x + 0.14]
        hook_pts = top[top[:, 0] >= tool_x + 0.155]

        y_handle = None
        if len(handle) >= 10:
            hy_min = float(np.percentile(handle[:, 1], 1.0))
            hy_max = float(np.percentile(handle[:, 1], 99.0))
            if 0.032 < (hy_max - hy_min) < 0.068:
                y_handle = 0.5 * (hy_min + hy_max)

        y_hook = None
        if len(hook_pts) >= 10:
            hky_min = float(np.percentile(hook_pts[:, 1], 1.0))
            hky_max = float(np.percentile(hook_pts[:, 1], 99.0))
            if 0.105 < (hky_max - hky_min) < 0.145:
                y_hook = 0.5 * ((hky_min + 0.025) + (hky_max - 0.1))

        if y_handle is not None and y_hook is not None:
            tool_y = 0.7 * y_handle + 0.3 * y_hook
        elif y_handle is not None:
            tool_y = y_handle
        elif y_hook is not None:
            tool_y = y_hook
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

    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10

    cube_xyz = ctx.get('cube_xyz')
    far_cube = False
    if cube_xyz is not None:
        cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
        est_tcp_x = cx + 0.045 - (0.15 - 0.03)
        est_tcp_y = cy - 0.062
        if math.hypot(est_tcp_x - base_x, est_tcp_y - base_y) > 0.58:
            far_cube = True

    if far_cube:
        dx_cands = (0.020, 0.025, 0.030, 0.035, 0.040, 0.016)
    else:
        dx_cands = (0.030, 0.025, 0.035, 0.040, 0.020)

    robot.open()
    chosen_z = grasp_z
    chosen_lz = lift_z
    for dx in dx_cands:
        cand_x = tx + dx
        ok_hover = False
        for lz in (lift_z, tz + 0.08):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lz = lz
                ok_hover = True
                break
        if ok_hover:
            ok_down = False
            for gz in (grasp_z, grasp_z + 0.005):
                if robot.move([cand_x, grasp_y, gz], 0.0):
                    chosen_z = gz
                    ok_down = True
                    break
            if ok_down:
                grasp_dx = dx
                break
            robot.move([cand_x, grasp_y, chosen_lz], 0.0)

    robot.close()
    if not robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0):
        robot.move([tx + grasp_dx, grasp_y, tz + 0.08], 0.0)
        lift_z = tz + 0.08

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008
    ctx['tcp_xyz'] = [tx + grasp_dx, grasp_y, lift_z]
    ctx['tcp_yaw'] = 0.0


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    cube_half = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))
    cube_half = max(0.02, min(0.0285, cube_half))

    base_x = -0.615
    base_y = 0.0
    grasp_dx = ctx['grasp_dx']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])
    prev_xyz = list(ctx.get('tcp_xyz', [cx - 0.15, cy - 0.06, lift_z]))

    if cy >= 0.0:
        dys_primary = (0.064, 0.074, 0.056)
        dys_tight = (0.072, 0.080, 0.060)
    else:
        dys_primary = (0.058, 0.052, 0.066)
        dys_tight = (0.052, 0.048, 0.060)

    lz_primary = (lift_z, tz + 0.080, tz + 0.068)
    lz_extra = (lift_z, tz + 0.080, tz + 0.068, tz + 0.130)
    dz_cands = (tz + 0.008, tz + 0.012, tz + 0.016)

    cands = []
    for margin in (0.028, 0.022, 0.016):
        for hdy in dys_primary:
            cands.append((0.0, margin, hdy, lz_primary))
    for margin in (0.010, 0.006, 0.003):
        for hdy in dys_tight:
            cands.append((0.0, margin, hdy, lz_extra))

    neg_yaws = (-0.15, -0.28, -0.40)
    for yaw in neg_yaws:
        for margin in (0.022, 0.012, 0.005):
            for hdy in (0.058, 0.050, 0.068):
                cands.append((yaw, margin, hdy, lz_extra))

    if cy > 0.08:
        for yaw in (0.15, 0.28):
            for margin in (0.022, 0.012, 0.005):
                for hdy in (0.068, 0.076):
                    cands.append((yaw, margin, hdy, lz_extra))

    lx = 0.15 - grasp_dx
    chosen = None
    tried_xy = set()

    for yaw, margin, hdy, lzs in cands:
        extra_margin = 0.028 * abs(math.sin(yaw)) if yaw < 0.0 else 0.0
        wx = lx * math.cos(yaw) - hdy * math.sin(yaw)
        wy = lx * math.sin(yaw) + hdy * math.cos(yaw)
        target_hx = cx + cube_half + margin + extra_margin
        tcp_x = target_hx - wx
        tcp_y = cy - wy

        if math.hypot(tcp_x - base_x, tcp_y - base_y) > 0.78:
            continue

        key = (round(tcp_x, 3), round(tcp_y, 3), round(yaw, 2))
        if key in tried_xy:
            continue
        tried_xy.add(key)

        ok_hover = False
        chosen_lz = lift_z
        for lz in lzs:
            if robot.move([tcp_x, tcp_y, lz], yaw):
                chosen_lz = lz
                ok_hover = True
                break
            dist = math.hypot(tcp_x - prev_xyz[0], tcp_y - prev_xyz[1])
            if dist > 0.14:
                mid_x = 0.5 * (prev_xyz[0] + tcp_x)
                mid_y = 0.5 * (prev_xyz[1] + tcp_y)
                mid_z = max(lz, prev_xyz[2])
                if robot.move([mid_x, mid_y, mid_z], 0.5 * (ctx.get('tcp_yaw', 0.0) + yaw)):
                    prev_xyz = [mid_x, mid_y, mid_z]
                    ctx['tcp_yaw'] = 0.5 * (ctx.get('tcp_yaw', 0.0) + yaw)
                    if robot.move([tcp_x, tcp_y, lz], yaw):
                        chosen_lz = lz
                        ok_hover = True
                        break
        if not ok_hover:
            continue

        prev_xyz = [tcp_x, tcp_y, chosen_lz]
        ctx['tcp_yaw'] = yaw
        chosen_dz = None
        for dz in dz_cands:
            if robot.move([tcp_x, tcp_y, dz], yaw):
                chosen_dz = dz
                break
        if chosen_dz is not None:
            chosen = (tcp_x, tcp_y, yaw, hdy, chosen_lz, chosen_dz)
            break

    if chosen is None:
        hdy = 0.0625
        tcp_x = cx + cube_half + 0.015 - lx
        tcp_y = cy - hdy
        robot.move([tcp_x, tcp_y, tz + 0.008], 0.0)
        chosen = (tcp_x, tcp_y, 0.0, hdy, lift_z, tz + 0.008)

    hook_x, hook_y, hook_yaw, hook_dy, chosen_lz, chosen_dz = chosen
    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_dy'] = hook_dy
    ctx['lift_z'] = chosen_lz
    ctx['down_z'] = chosen_dz
    ctx['tcp_xyz'] = [hook_x, hook_y, chosen_dz]
    ctx['tcp_yaw'] = hook_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    grasp_dx = ctx['grasp_dx']
    lx = 0.15 - grasp_dx
    tz = float(ctx['tool_xyz'][2])

    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_dy = float(ctx['hook_dy'])
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    cube_xyz = ctx['cube_xyz']
    curr_cx, curr_cy = float(cube_xyz[0]), float(cube_xyz[1])

    for attempt in range(3):
        if hook_yaw < -0.05:
            ux = -math.cos(hook_yaw)
            uy = -math.sin(hook_yaw)
        else:
            ux = -1.0
            uy = 0.0

        desired_dist = 0.44
        best_s = 0.0
        best_dist = math.hypot(curr_cx - base_x, curr_cy - base_y)
        for k in range(1, 56):
            s = k * 0.01
            ntx = hook_x + s * ux
            nty = hook_y + s * uy
            if math.hypot(ntx - base_x, nty - base_y) < 0.28:
                break
            if abs(nty) > 0.42:
                break
            ncx = curr_cx + s * ux
            ncy = curr_cy + s * uy
            ndist = math.hypot(ncx - base_x, ncy - base_y)
            if ndist <= best_dist:
                best_dist = ndist
                best_s = s
                if ndist <= desired_dist:
                    break
            else:
                break

        steps = max(1, int(math.ceil(best_s / 0.045)))
        curr_x = hook_x
        curr_y = hook_y
        curr_z = down_z
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x + best_s * ux * frac
            ny = hook_y + best_s * uy * frac
            if robot.move([nx, ny, curr_z], hook_yaw):
                curr_x = nx
                curr_y = ny
            elif robot.move([nx, ny, curr_z + 0.005], hook_yaw):
                curr_x = nx
                curr_y = ny
                curr_z = curr_z + 0.005

        if not robot.move([curr_x, curr_y, lift_z], hook_yaw):
            robot.move([curr_x, curr_y, tz + 0.080], hook_yaw)
        if not robot.move([curr_x, curr_y - 0.10, lift_z], hook_yaw):
            if not robot.move([curr_x, curr_y - 0.07, lift_z], hook_yaw):
                robot.move([curr_x - 0.06, curr_y, lift_z], hook_yaw)

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 2:
            break

        curr_cx, curr_cy = ncx, ncy
        cube_half = 0.02 * (abs(math.cos(float(new_cube_yaw))) + abs(math.sin(float(new_cube_yaw))))
        cube_half = max(0.02, min(0.0285, cube_half))

        rehook_ok = False
        rehook_yaws = (0.0, -0.18) if ncy < 0.0 else (0.0, -0.18, 0.18)
        for ryaw in rehook_yaws:
            extra_m = 0.028 * abs(math.sin(ryaw)) if ryaw < 0.0 else 0.0
            for margin in (0.026, 0.018, 0.010, 0.004):
                for hdy in ((0.062, 0.072) if ncy >= 0.0 else (0.056, 0.048)):
                    wx = lx * math.cos(ryaw) - hdy * math.sin(ryaw)
                    wy = lx * math.sin(ryaw) + hdy * math.cos(ryaw)
                    cand_x = (ncx + cube_half + margin + extra_m) - wx
                    cand_y = ncy - wy
                    if math.hypot(cand_x - base_x, cand_y - base_y) > 0.78:
                        continue
                    if robot.move([cand_x, cand_y, lift_z], ryaw):
                        if robot.move([cand_x, cand_y, down_z], ryaw) or robot.move([cand_x, cand_y, tz + 0.012], ryaw):
                            hook_x = cand_x
                            hook_y = cand_y
                            hook_yaw = ryaw
                            hook_dy = hdy
                            rehook_ok = True
                            break
                if rehook_ok:
                    break
            if rehook_ok:
                break
        if not rehook_ok:
            break