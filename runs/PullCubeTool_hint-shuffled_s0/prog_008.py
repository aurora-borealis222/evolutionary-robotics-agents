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
    for dx in (0.022, 0.028, 0.035, 0.045):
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
    ctx['hook_hy'] = 0.060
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
    opt_yaw = alpha

    if abs(cy) > 0.20:
        raw_yaws = [opt_yaw, 0.0, opt_yaw + 0.18, opt_yaw - 0.18, 0.5 * opt_yaw, opt_yaw + 0.35, opt_yaw - 0.35]
    else:
        raw_yaws = [0.0, opt_yaw, opt_yaw + 0.18, opt_yaw - 0.18, 0.5 * opt_yaw, opt_yaw + 0.35, opt_yaw - 0.35]

    yaw_candidates = []
    for yw in raw_yaws:
        if abs(yw) > 1.55:
            continue
        if all(abs(yw - prev) > 0.07 for prev in yaw_candidates):
            yaw_candidates.append(yw)

    height_candidates = []
    for lz in (lift_z, tz + 0.078, tz + 0.062, tz + 0.052):
        if all(abs(lz - prev) > 0.005 for prev in height_candidates):
            height_candidates.append(lz)

    down_candidates = [down_z, tz + 0.014, tz + 0.006]

    placed = False
    hook_x = None
    hook_y = None
    hook_yaw = 0.0
    hook_hy = 0.060
    chosen_lift_z = lift_z
    chosen_down_z = down_z
    chosen_margin = 0.020
    chosen_cube_proj = 0.020

    for yw in yaw_candidates:
        cyaw = math.cos(yw)
        syaw = math.sin(yw)
        cube_proj = 0.02 * (abs(math.cos(yw - cube_yaw)) + abs(math.sin(yw - cube_yaw)))
        min_hy = 0.025 + cube_proj + 0.004
        max_hy = min(0.088, 0.100 - cube_proj)
        if min_hy <= max_hy:
            mid_hy = 0.5 * (min_hy + max_hy)
            hy_raw = (min(max_hy, max(min_hy, 0.058)), mid_hy, min_hy + 0.002, max_hy - 0.002)
            hy_list = []
            for h in hy_raw:
                if min_hy <= h <= max_hy and all(abs(h - prev) > 0.003 for prev in hy_list):
                    hy_list.append(h)
        else:
            hy_list = [min(0.085, max(0.055, 0.5 * (min_hy + 0.100 - cube_proj)))]

        mid_tried = False
        for margin in (0.020, 0.010, 0.004):
            d = cube_proj + margin
            vx = hook_dx_inner - d
            for hy in hy_list:
                gx = cx - (vx * cyaw - hy * syaw)
                gy = cy - (vx * syaw + hy * cyaw)

                for lz in height_candidates:
                    ok_lift = robot.move([gx, gy, lz], yw)
                    if not ok_lift and not mid_tried and abs(yw - curr_yaw) > 0.15:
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
                            chosen_margin = margin
                            chosen_cube_proj = cube_proj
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
        hy = 0.060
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
    ctx['hook_margin'] = chosen_margin
    ctx['hook_cube_proj'] = chosen_cube_proj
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
    hook_hy = float(ctx.get('hook_hy', 0.060))
    hook_margin = float(ctx.get('hook_margin', 0.020))
    hook_cube_proj = float(ctx.get('hook_cube_proj', 0.020))
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])

    curr_x = hook_x
    curr_y = hook_y

    for attempt in range(4):
        cyaw = math.cos(hook_yaw)
        syaw = math.sin(hook_yaw)

        est_d = hook_cube_proj + hook_margin
        est_cx = hook_x + (hook_dx_inner - est_d) * cyaw - hook_hy * syaw
        est_cy = hook_y + (hook_dx_inner - est_d) * syaw + hook_hy * cyaw

        bx = -cyaw
        by = -syaw
        tx_vec = -syaw
        ty_vec = cyaw

        to_base_x = base_x - est_cx
        to_base_y = base_y - est_cy
        comp_b = to_base_x * bx + to_base_y * by
        comp_t = to_base_x * tx_vec + to_base_y * ty_vec

        if comp_b > 0.02:
            if comp_t > 0.0:
                drift = min(0.55, comp_t / max(0.05, comp_b))
            else:
                drift = 0.05
            raw_pdx = bx + drift * tx_vec
            raw_pdy = by + drift * ty_vec
            pn = math.hypot(raw_pdx, raw_pdy)
            pdx = raw_pdx / pn
            pdy = raw_pdy / pn

            rel_x = est_cx - base_x
            rel_y = est_cy - base_y
            proj = -(rel_x * pdx + rel_y * pdy)
            closest_sq = max(0.0, rel_x * rel_x + rel_y * rel_y - proj * proj)
            desired_dist = 0.40
            if closest_sq < desired_dist * desired_dist:
                back = math.sqrt(max(0.0, desired_dist * desired_dist - closest_sq))
                pull_dist = max(0.0, proj - back)
            else:
                pull_dist = max(0.0, proj)

            if pull_dist > 0.0:
                pull_dist += min(0.025, hook_margin)

            max_grip_proj = -((hook_x - base_x) * pdx + (hook_y - base_y) * pdy) - 0.24
            pull_dist = min(pull_dist, max(0.0, max_grip_proj))
            pull_dist = min(pull_dist, 0.58)
        else:
            pdx = bx
            pdy = by
            pull_dist = 0.0

        steps = max(1, int(math.ceil(pull_dist / 0.040)))
        curr_x = hook_x
        curr_y = hook_y
        active_z = down_z
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x + pdx * pull_dist * frac
            ny = hook_y + pdy * pull_dist * frac
            if math.hypot(nx - base_x, ny - base_y) < 0.22:
                break
            if robot.move([nx, ny, active_z], hook_yaw):
                curr_x = nx
                curr_y = ny
                continue
            moved = False
            if active_z < tz + 0.013 and robot.move([nx, ny, tz + 0.014], hook_yaw):
                active_z = tz + 0.014
                curr_x = nx
                curr_y = ny
                moved = True
            if not moved:
                mx = 0.5 * (curr_x + nx)
                my = 0.5 * (curr_y + ny)
                if robot.move([mx, my, active_z], hook_yaw):
                    curr_x = mx
                    curr_y = my
                else:
                    step_len = pull_dist / float(steps)
                    sx = curr_x + bx * step_len
                    sy = curr_y + by * step_len
                    if math.hypot(sx - base_x, sy - base_y) >= 0.22 and robot.move([sx, sy, active_z], hook_yaw):
                        curr_x = sx
                        curr_y = sy
                break

        lifted_z = lift_z
        for lz in (lift_z, tz + 0.078, tz + 0.062, tz + 0.052):
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                lifted_z = lz
                break

        res = None
        clear_offsets = (
            (0.0, -0.095),
            (-0.04, -0.115),
            (0.04, -0.095),
            (0.0, -0.135),
            (-0.09, -0.06),
            (0.0, 0.095),
        )
        start_x = curr_x
        start_y = curr_y
        for ox, oy in clear_offsets:
            clr_x = start_x + ox * cyaw - oy * syaw
            clr_y = start_y + ox * syaw + oy * cyaw
            if robot.move([clr_x, clr_y, lifted_z], hook_yaw):
                curr_x = clr_x
                curr_y = clr_y
                res = robot.find_color('blue')
                if res is not None:
                    break
        if res is None:
            res = robot.find_color('blue')
        if res is None:
            break

        ncx, ncy = float(res[0][0]), float(res[0][1])
        nc_yaw = float(res[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 3:
            ctx['cube_xyz'] = np.array(res[0], dtype=float)
            ctx['cube_yaw'] = nc_yaw
            break

        ctx['cube_xyz'] = np.array(res[0], dtype=float)
        ctx['cube_yaw'] = nc_yaw
        ctx['curr_x'] = curr_x
        ctx['curr_y'] = curr_y
        ctx['curr_yaw'] = hook_yaw
        ctx['lift_z'] = lifted_z

        alpha = math.atan2(ncy - base_y, ncx - base_x)
        raw_re_yaws = [alpha, 0.0, alpha + 0.18, alpha - 0.18, 0.5 * alpha, alpha + 0.35, alpha - 0.35]
        re_yaws = []
        for yw in raw_re_yaws:
            if abs(yw) > 1.55:
                continue
            if all(abs(yw - prev) > 0.07 for prev in re_yaws):
                re_yaws.append(yw)

        rehooked = False
        for yw in re_yaws:
            cyw = math.cos(yw)
            syw = math.sin(yw)
            cube_proj = 0.02 * (abs(math.cos(yw - nc_yaw)) + abs(math.sin(yw - nc_yaw)))
            min_hy = 0.025 + cube_proj + 0.004
            max_hy = min(0.088, 0.100 - cube_proj)
            if min_hy <= max_hy:
                hy_list = [min(max_hy, max(min_hy, 0.058)), 0.5 * (min_hy + max_hy)]
                if abs(hy_list[1] - hy_list[0]) < 0.004:
                    hy_list = [hy_list[0]]
            else:
                hy_list = [min(0.085, max(0.055, 0.5 * (min_hy + 0.100 - cube_proj)))]

            mid_tried = False
            for margin in (0.022, 0.012, 0.005):
                vx = hook_dx_inner - (cube_proj + margin)
                for hy in hy_list:
                    gx = ncx - (vx * cyw - hy * syw)
                    gy = ncy - (vx * syw + hy * cyw)
                    for lz in (lifted_z, tz + 0.078, tz + 0.062, tz + 0.052):
                        ok_lift = robot.move([gx, gy, lz], yw)
                        if not ok_lift and not mid_tried and abs(yw - hook_yaw) > 0.15:
                            mid_tried = True
                            mx = 0.5 * (curr_x + gx)
                            my = 0.5 * (curr_y + gy)
                            if robot.move([mx, my, lz], yw):
                                curr_x = mx
                                curr_y = my
                                hook_yaw = yw
                                ok_lift = robot.move([gx, gy, lz], yw)
                        if ok_lift:
                            curr_x = gx
                            curr_y = gy
                            for dz in (down_z, tz + 0.014, tz + 0.006):
                                if robot.move([gx, gy, dz], yw):
                                    hook_x = gx
                                    hook_y = gy
                                    hook_yaw = yw
                                    hook_hy = hy
                                    hook_margin = margin
                                    hook_cube_proj = cube_proj
                                    lift_z = lz
                                    down_z = dz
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