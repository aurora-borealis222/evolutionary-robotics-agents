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
        tool_y = 0.5 * (hy_min + hy_max)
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
    lift_z = tz + 0.095

    robot.open()
    grasped = False
    for dx in (0.025, 0.032, 0.022, 0.040):
        cand_x = tx + dx
        for lz in (tz + 0.095, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                    grasp_dx = dx
                    lift_z = lz
                    grasped = True
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if grasped:
            break

    robot.close()
    for lz in (lift_z, tz + 0.08, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            lift_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['curr_x'] = tx + grasp_dx
    ctx['curr_y'] = grasp_y
    ctx['curr_yaw'] = 0.0
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_hy'] = 0.0625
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
    curr_x = float(ctx.get('curr_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    curr_y = float(ctx.get('curr_y', ctx['tool_xyz'][1]))
    curr_yaw = float(ctx.get('curr_yaw', 0.0))

    alpha = math.atan2(cy - base_y, cx - base_x)
    beta = math.atan2(0.0625, max(0.05, hook_dx_inner - 0.025))
    opt_yaw = alpha - beta

    raw_yaws = [0.0, opt_yaw, opt_yaw + 0.20, opt_yaw - 0.20, 0.5 * opt_yaw, opt_yaw - 0.40]
    yaw_candidates = []
    for yw in raw_yaws:
        if abs(yw) > 1.55:
            continue
        if all(abs(yw - prev) > 0.08 for prev in yaw_candidates):
            yaw_candidates.append(yw)

    height_candidates = []
    for lz in (lift_z, tz + 0.090, tz + 0.078, tz + 0.065, tz + 0.055):
        if all(abs(lz - prev) > 0.005 for prev in height_candidates):
            height_candidates.append(lz)

    down_candidates = [down_z, tz + 0.014]

    placed = False
    hook_x = None
    hook_y = None
    hook_yaw = 0.0
    hook_hy = 0.0625
    chosen_lift_z = lift_z
    chosen_down_z = down_z

    for yw in yaw_candidates:
        cyaw = math.cos(yw)
        syaw = math.sin(yw)
        cube_proj = 0.02 * (abs(math.cos(yw - cube_yaw)) + abs(math.sin(yw - cube_yaw)))
        min_hy = 0.025 + cube_proj + 0.004
        max_hy = 0.100 - cube_proj - 0.004
        if min_hy > max_hy:
            hy_list = [0.0625]
        else:
            mid_hy = 0.5 * (min_hy + max_hy)
            hy_raw = (mid_hy, max(min_hy, mid_hy - 0.005), min(max_hy, mid_hy + 0.005))
            hy_list = []
            for h in hy_raw:
                if all(abs(h - prev) > 0.002 for prev in hy_list):
                    hy_list.append(h)

        mid_tried = False
        for margin in (0.022, 0.014, 0.006, 0.003):
            d = cube_proj + margin
            vx = hook_dx_inner - d
            for hy in hy_list:
                gx = cx - (vx * cyaw - hy * syaw)
                gy = cy - (vx * syaw + hy * cyaw)

                for lz in height_candidates:
                    ok_lift = robot.move([gx, gy, lz], yw)
                    if not ok_lift and not mid_tried and (abs(yw - curr_yaw) > 0.15 or math.hypot(gx - curr_x, gy - curr_y) > 0.18):
                        mid_tried = True
                        mx = 0.5 * (curr_x + gx)
                        my = 0.5 * (curr_y + gy)
                        if robot.move([mx, my, lz], yw):
                            curr_x = mx
                            curr_y = my
                            curr_yaw = yw
                            ok_lift = robot.move([gx, gy, lz], yw)
                    if not ok_lift:
                        continue

                    curr_x = gx
                    curr_y = gy
                    curr_yaw = yw
                    chosen_lift_z = lz

                    for dz in down_candidates:
                        if robot.move([gx, gy, dz], yw):
                            hook_x = gx
                            hook_y = gy
                            hook_yaw = yw
                            hook_hy = hy
                            chosen_down_z = dz
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    break
            if placed:
                break
        if placed:
            break

    if not placed:
        hy = 0.0625
        d = 0.02 + 0.015
        hook_x = cx - (hook_dx_inner - d)
        hook_y = cy - hy
        hook_yaw = 0.0
        hook_hy = hy
        robot.move([hook_x, hook_y, down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_hy'] = hook_hy
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z
    ctx['curr_x'] = hook_x
    ctx['curr_y'] = hook_y
    ctx['curr_yaw'] = hook_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_hy = float(ctx.get('hook_hy', 0.0625))
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])

    cube_xyz = ctx.get('cube_xyz')
    cube_x = float(cube_xyz[0]) if cube_xyz is not None else None
    cube_y = float(cube_xyz[1]) if cube_xyz is not None else None
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    curr_x = hook_x
    curr_y = hook_y

    for attempt in range(4):
        cyaw = math.cos(hook_yaw)
        syaw = math.sin(hook_yaw)

        if cube_x is not None and cube_y is not None:
            est_cx = cube_x
            est_cy = cube_y
        else:
            est_cx = hook_x + (hook_dx_inner - 0.02) * cyaw - hook_hy * syaw
            est_cy = hook_y + (hook_dx_inner - 0.02) * syaw + hook_hy * cyaw

        prev_dist = math.hypot(est_cx - base_x, est_cy - base_y)

        fx = cyaw
        fy = syaw
        lx = -syaw
        ly = cyaw

        to_base_x = base_x - est_cx
        to_base_y = base_y - est_cy
        b_dot_l = to_base_x * lx + to_base_y * ly
        b_dot_back = to_base_x * (-fx) + to_base_y * (-fy)

        cube_proj = 0.02 * (abs(math.cos(hook_yaw - cube_yaw)) + abs(math.sin(hook_yaw - cube_yaw)))
        if b_dot_l > 0.0:
            ratio = b_dot_l / max(0.05, b_dot_back)
            eps = min(0.15, max(0.04, 0.5 * ratio))
        else:
            gap_to_handle = max(0.0, hook_hy - (0.025 + cube_proj + 0.002))
            eps = min(0.04, gap_to_handle / 0.30)

        pdx = -fx + eps * lx
        pdy = -fy + eps * ly
        pnorm = math.hypot(pdx, pdy)
        if pnorm > 1e-6:
            pdx /= pnorm
            pdy /= pnorm
        else:
            pdx = -cyaw
            pdy = -syaw

        rel_x = est_cx - base_x
        rel_y = est_cy - base_y
        proj = -(rel_x * pdx + rel_y * pdy)
        closest_sq = max(0.0, rel_x * rel_x + rel_y * rel_y - proj * proj)
        desired_dist = 0.42
        if closest_sq < desired_dist * desired_dist:
            back = math.sqrt(max(0.0, desired_dist * desired_dist - closest_sq))
            pull_dist = max(0.0, proj - back)
        else:
            pull_dist = max(0.0, proj)

        max_grip_proj = -((hook_x - base_x) * pdx + (hook_y - base_y) * pdy) - 0.24
        if max_grip_proj > 0.0:
            pull_dist = min(pull_dist, max_grip_proj)
        pull_dist = min(pull_dist, 0.55)

        active_down_z = down_z
        steps = max(1, int(math.ceil(pull_dist / 0.030)))
        curr_x = hook_x
        curr_y = hook_y
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x + pdx * pull_dist * frac
            ny = hook_y + pdy * pull_dist * frac
            if robot.move([nx, ny, active_down_z], hook_yaw):
                curr_x = nx
                curr_y = ny
            else:
                moved = False
                for s_frac in (0.5, 0.25):
                    mx = curr_x + (nx - curr_x) * s_frac
                    my = curr_y + (ny - curr_y) * s_frac
                    if robot.move([mx, my, active_down_z], hook_yaw):
                        curr_x = mx
                        curr_y = my
                        moved = True
                        break
                if not moved:
                    alt_dz = min(tz + 0.016, active_down_z + 0.006)
                    if alt_dz > active_down_z + 0.001 and robot.move([curr_x, curr_y, alt_dz], hook_yaw):
                        active_down_z = alt_dz
                        if robot.move([nx, ny, active_down_z], hook_yaw):
                            curr_x = nx
                            curr_y = ny
                            continue
                break

        lifted_z = lift_z
        lift_cands = []
        for lz in (max(lift_z, tz + 0.088), lift_z, tz + 0.075, tz + 0.062, tz + 0.052):
            if all(abs(lz - prev) > 0.004 for prev in lift_cands):
                lift_cands.append(lz)
        for lz in lift_cands:
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                lifted_z = lz
                break

        cleared = False
        for c_off_y, c_off_x in ((0.09, 0.0), (0.06, 0.0), (0.0, 0.07)):
            clr_x = curr_x + c_off_y * syaw - c_off_x * cyaw
            clr_y = curr_y - c_off_y * cyaw - c_off_x * syaw
            if robot.move([clr_x, clr_y, lifted_z], hook_yaw):
                curr_x = clr_x
                curr_y = clr_y
                cleared = True
                break

        res = robot.find_color('blue')
        if res is None:
            for lz in (tz + 0.105, lifted_z + 0.02, lifted_z):
                if robot.move([curr_x, curr_y, lz], hook_yaw):
                    lifted_z = lz
                    break
            clr_x = curr_x + 0.12 * syaw - 0.06 * cyaw
            clr_y = curr_y - 0.12 * cyaw - 0.06 * syaw
            if robot.move([clr_x, clr_y, lifted_z], hook_yaw):
                curr_x = clr_x
                curr_y = clr_y
            res = robot.find_color('blue')
            if res is None:
                break

        ncx, ncy = float(res[0][0]), float(res[0][1])
        nc_yaw = float(res[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        progress = prev_dist - dist_from_base

        ctx['cube_xyz'] = np.array(res[0], dtype=float)
        ctx['cube_yaw'] = nc_yaw
        ctx['curr_x'] = curr_x
        ctx['curr_y'] = curr_y
        ctx['curr_yaw'] = hook_yaw
        ctx['lift_z'] = lifted_z

        if dist_from_base < 0.55 or (dist_from_base < 0.58 and attempt >= 2) or attempt == 3:
            break

        prev_yaw = hook_yaw
        alpha = math.atan2(ncy - base_y, ncx - base_x)
        beta = math.atan2(0.0625, max(0.05, hook_dx_inner - 0.025))
        opt_yaw = alpha - beta

        if progress < 0.03:
            raw_yaws = [opt_yaw, opt_yaw - 0.20, opt_yaw + 0.20, 0.5 * opt_yaw, opt_yaw - 0.40, 0.0]
            re_yaws = []
            for yw in raw_yaws:
                if abs(yw) <= 1.55 and abs(yw - prev_yaw) > 0.08 and all(abs(yw - prev) > 0.08 for prev in re_yaws):
                    re_yaws.append(yw)
            re_yaws.append(prev_yaw)
        else:
            raw_yaws = [prev_yaw, opt_yaw, 0.0, opt_yaw - 0.20, opt_yaw + 0.20]
            re_yaws = []
            for yw in raw_yaws:
                if abs(yw) <= 1.55 and all(abs(yw - prev) > 0.08 for prev in re_yaws):
                    re_yaws.append(yw)

        re_heights = []
        for lz in (tz + 0.095, lifted_z, tz + 0.080, tz + 0.065, tz + 0.055):
            if all(abs(lz - prev) > 0.005 for prev in re_heights):
                re_heights.append(lz)

        re_downs = []
        for dz in (tz + 0.008, down_z, tz + 0.014):
            if all(abs(dz - prev) > 0.002 for prev in re_downs):
                re_downs.append(dz)

        rehooked = False
        for yw in re_yaws:
            cyw = math.cos(yw)
            syw = math.sin(yw)
            nc_proj = 0.02 * (abs(math.cos(yw - nc_yaw)) + abs(math.sin(yw - nc_yaw)))
            min_hy = 0.025 + nc_proj + 0.004
            max_hy = 0.100 - nc_proj - 0.004
            if min_hy > max_hy:
                hy_list = [0.0625]
            else:
                mid_hy = 0.5 * (min_hy + max_hy)
                tight_hy = max(min_hy, mid_hy - 0.005)
                wide_hy = min(max_hy, mid_hy + 0.005)
                hy_raw = (tight_hy, mid_hy, wide_hy) if progress < 0.03 else (mid_hy, tight_hy, wide_hy)
                hy_list = []
                for h in hy_raw:
                    if all(abs(h - prev) > 0.002 for prev in hy_list):
                        hy_list.append(h)

            mid_tried = False
            for margin in (0.022, 0.014, 0.006, 0.003):
                vx = hook_dx_inner - (nc_proj + margin)
                for hy in hy_list:
                    gx = ncx - (vx * cyw - hy * syw)
                    gy = ncy - (vx * syw + hy * cyw)
                    for lz in re_heights:
                        ok_lift = robot.move([gx, gy, lz], yw)
                        if not ok_lift and not mid_tried and (abs(yw - hook_yaw) > 0.15 or math.hypot(gx - curr_x, gy - curr_y) > 0.18):
                            mid_tried = True
                            mx = 0.5 * (curr_x + gx)
                            my = 0.5 * (curr_y + gy)
                            if robot.move([mx, my, lz], yw):
                                curr_x = mx
                                curr_y = my
                                ok_lift = robot.move([gx, gy, lz], yw)
                        if not ok_lift:
                            continue
                        curr_x = gx
                        curr_y = gy
                        for dz in re_downs:
                            if robot.move([gx, gy, dz], yw):
                                hook_x = gx
                                hook_y = gy
                                hook_yaw = yw
                                hook_hy = hy
                                lift_z = lz
                                down_z = dz
                                cube_x = ncx
                                cube_y = ncy
                                cube_yaw = nc_yaw
                                rehooked = True
                                break
                        if rehooked:
                            break
                    if rehooked:
                        break
                if rehooked:
                    break
            if rehooked:
                break
        if not rehooked:
            break

    ctx['curr_x'] = curr_x
    ctx['curr_y'] = curr_y
    ctx['curr_yaw'] = hook_yaw