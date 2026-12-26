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
    ctx['curr_z'] = lift_z
    ctx['curr_yaw'] = 0.0
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_hy'] = 0.065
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
    curr_z = float(ctx.get('curr_z', lift_z))
    curr_yaw = float(ctx.get('curr_yaw', 0.0))

    alpha = math.atan2(cy - base_y, cx - base_x)
    beta = math.atan2(0.065, max(0.04, hook_dx_inner - 0.040))
    opt_yaw = alpha - beta

    raw_yaws = [
        0.0,
        opt_yaw,
        0.5 * opt_yaw,
        opt_yaw + 0.18,
        opt_yaw - 0.18,
        opt_yaw + 0.36,
        opt_yaw - 0.36,
        opt_yaw - 0.55,
        opt_yaw + 0.55,
        -0.35,
        -0.70,
        -1.05,
        0.35,
    ]
    yaw_candidates = []
    for yw in raw_yaws:
        if abs(yw) > 1.55:
            continue
        if all(abs(yw - prev) > 0.07 for prev in yaw_candidates):
            yaw_candidates.append(yw)

    height_candidates = []
    for lz in (lift_z, tz + 0.085, tz + 0.072, tz + 0.060, tz + 0.050):
        if all(abs(lz - prev) > 0.005 for prev in height_candidates):
            height_candidates.append(lz)

    down_candidates = [down_z, tz + 0.014, tz + 0.020]

    placed = False
    hook_x = None
    hook_y = None
    hook_yaw = 0.0
    hook_hy = 0.065
    chosen_lift_z = lift_z
    chosen_down_z = down_z

    rot_tried = set()
    mid_tried = set()

    for margin in (0.024, 0.016, 0.010, 0.005):
        for yw in yaw_candidates:
            cyaw = math.cos(yw)
            syaw = math.sin(yw)
            cube_proj = 0.02 * (abs(math.cos(yw - cube_yaw)) + abs(math.sin(yw - cube_yaw)))
            min_hy = 0.025 + cube_proj + 0.005
            ideal_hy = min(0.086, max(min_hy, 0.064))

            if abs(yw) < 0.05 and cy < 0.0:
                hy_raw = (ideal_hy - 0.006, ideal_hy, ideal_hy + 0.008)
            else:
                hy_raw = (ideal_hy, ideal_hy + 0.008, ideal_hy - 0.008)

            hy_list = []
            for h in hy_raw:
                if min_hy <= h <= 0.092 and all(abs(h - prev) > 0.003 for prev in hy_list):
                    hy_list.append(h)
            if not hy_list:
                hy_list = [min(0.090, max(0.025 + cube_proj + 0.003, 0.065))]

            d = cube_proj + margin
            vx = hook_dx_inner - d
            if vx < 0.02:
                continue

            yw_key = int(round(yw * 20.0))

            for hy in hy_list:
                gx = cx - (vx * cyaw - hy * syaw)
                gy = cy - (vx * syaw + hy * cyaw)

                for lz in height_candidates:
                    ok_lift = robot.move([gx, gy, lz], yw)
                    if not ok_lift and abs(yw - curr_yaw) > 0.12 and yw_key not in rot_tried:
                        rot_tried.add(yw_key)
                        if robot.move([curr_x, curr_y, lz], yw):
                            curr_z = lz
                            curr_yaw = yw
                            ok_lift = robot.move([gx, gy, lz], yw)
                    if not ok_lift and abs(yw - curr_yaw) > 0.12 and yw_key not in mid_tried:
                        mid_tried.add(yw_key)
                        mx = 0.5 * (curr_x + gx)
                        my = 0.5 * (curr_y + gy)
                        if robot.move([mx, my, lz], yw):
                            curr_x = mx
                            curr_y = my
                            curr_z = lz
                            curr_yaw = yw
                            ok_lift = robot.move([gx, gy, lz], yw)
                    if not ok_lift:
                        continue

                    curr_x = gx
                    curr_y = gy
                    curr_z = lz
                    curr_yaw = yw
                    chosen_lift_z = lz

                    for dz in down_candidates:
                        if robot.move([gx, gy, dz], yw):
                            hook_x = gx
                            hook_y = gy
                            hook_yaw = yw
                            hook_hy = hy
                            chosen_down_z = dz
                            curr_z = dz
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
        sweep_yaws = [opt_yaw + 0.15 * k for k in range(-6, 7)] + [0.0]
        for margin in (0.014, 0.006, 0.002):
            for yw in sweep_yaws:
                if abs(yw) > 1.75:
                    continue
                cyaw = math.cos(yw)
                syaw = math.sin(yw)
                cube_proj = 0.02 * (abs(math.cos(yw - cube_yaw)) + abs(math.sin(yw - cube_yaw)))
                hy = min(0.090, max(0.025 + cube_proj + 0.003, 0.065))
                vx = hook_dx_inner - (cube_proj + margin)
                if vx < 0.02:
                    continue
                gx = cx - (vx * cyaw - hy * syaw)
                gy = cy - (vx * syaw + hy * cyaw)
                for lz in (tz + 0.070, tz + 0.056, tz + 0.048):
                    if robot.move([gx, gy, lz], yw):
                        curr_x = gx
                        curr_y = gy
                        curr_z = lz
                        curr_yaw = yw
                        chosen_lift_z = lz
                        for dz in (down_z, tz + 0.016, tz + 0.022):
                            if robot.move([gx, gy, dz], yw):
                                hook_x = gx
                                hook_y = gy
                                hook_yaw = yw
                                hook_hy = hy
                                chosen_down_z = dz
                                curr_z = dz
                                placed = True
                                break
                    if placed:
                        break
                if placed:
                    break
            if placed:
                break

    if not placed:
        hy = 0.065
        d = 0.02 + 0.015
        hook_x = cx - (hook_dx_inner - d)
        hook_y = cy - hy
        hook_yaw = 0.0
        hook_hy = hy
        if robot.move([hook_x, hook_y, lift_z], 0.0):
            curr_x = hook_x
            curr_y = hook_y
            curr_z = lift_z
            curr_yaw = 0.0
        if robot.move([hook_x, hook_y, down_z], 0.0):
            curr_x = hook_x
            curr_y = hook_y
            curr_z = down_z
            curr_yaw = 0.0

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_hy'] = hook_hy
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z
    ctx['curr_x'] = curr_x
    ctx['curr_y'] = curr_y
    ctx['curr_z'] = curr_z
    ctx['curr_yaw'] = curr_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_hy = float(ctx.get('hook_hy', 0.065))
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])

    curr_x = hook_x
    curr_y = hook_y

    for attempt in range(3):
        cyaw = math.cos(hook_yaw)
        syaw = math.sin(hook_yaw)

        est_cx = hook_x + (hook_dx_inner - 0.02) * cyaw - hook_hy * syaw
        est_cy = hook_y + (hook_dx_inner - 0.02) * syaw + hook_hy * cyaw

        pdx = -cyaw
        pdy = -syaw

        rel_x = est_cx - base_x
        rel_y = est_cy - base_y
        proj = -(rel_x * pdx + rel_y * pdy)
        closest_sq = rel_x * rel_x + rel_y * rel_y - proj * proj
        desired_dist = 0.44
        if closest_sq < desired_dist * desired_dist:
            back = math.sqrt(max(0.0, desired_dist * desired_dist - closest_sq))
            pull_dist = max(0.0, proj - back)
        else:
            pull_dist = max(0.0, proj)

        max_grip_proj = -((hook_x - base_x) * pdx + (hook_y - base_y) * pdy) - 0.25
        if max_grip_proj > 0.0:
            pull_dist = min(pull_dist, max_grip_proj)
        pull_dist = min(pull_dist, 0.55)

        steps = max(1, int(math.ceil(pull_dist / 0.045)))
        curr_x = hook_x
        curr_y = hook_y
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x + pdx * pull_dist * frac
            ny = hook_y + pdy * pull_dist * frac
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x = nx
                curr_y = ny
            else:
                mx = 0.5 * (curr_x + nx)
                my = 0.5 * (curr_y + ny)
                if robot.move([mx, my, down_z], hook_yaw):
                    curr_x = mx
                    curr_y = my
                break

        lifted_z = lift_z
        for lz in (lift_z, tz + 0.078, tz + 0.062, tz + 0.052):
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                lifted_z = lz
                break

        clr_x = curr_x + 0.08 * syaw
        clr_y = curr_y - 0.08 * cyaw
        if robot.move([clr_x, clr_y, lifted_z], hook_yaw):
            curr_x = clr_x
            curr_y = clr_y

        res = robot.find_color('blue')
        if res is None:
            break
        ncx, ncy = float(res[0][0]), float(res[0][1])
        nc_yaw = float(res[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        ctx['cube_xyz'] = np.array(res[0], dtype=float)
        ctx['cube_yaw'] = nc_yaw
        ctx['curr_x'] = curr_x
        ctx['curr_y'] = curr_y
        ctx['curr_z'] = lifted_z
        ctx['curr_yaw'] = hook_yaw
        ctx['lift_z'] = lifted_z

        alpha = math.atan2(ncy - base_y, ncx - base_x)
        beta = math.atan2(0.065, max(0.04, hook_dx_inner - 0.040))
        opt_yaw = alpha - beta
        re_yaws = [0.0]
        if abs(opt_yaw) <= 1.55 and abs(opt_yaw) > 0.08:
            re_yaws.append(opt_yaw)

        rehooked = False
        for margin in (0.022, 0.012, 0.005):
            for yw in re_yaws:
                cyw = math.cos(yw)
                syw = math.sin(yw)
                cube_proj = 0.02 * (abs(math.cos(yw - nc_yaw)) + abs(math.sin(yw - nc_yaw)))
                hy = max(0.065, 0.025 + cube_proj + 0.005)
                vx = hook_dx_inner - (cube_proj + margin)
                gx = ncx - (vx * cyw - hy * syw)
                gy = ncy - (vx * syw + hy * cyw)
                for lz in (lifted_z, tz + 0.075, tz + 0.058):
                    if robot.move([gx, gy, lz], yw):
                        for dz in (down_z, tz + 0.014):
                            if robot.move([gx, gy, dz], yw):
                                hook_x = gx
                                hook_y = gy
                                hook_yaw = yw
                                hook_hy = hy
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
        if not rehooked:
            break

    ctx['curr_x'] = curr_x
    ctx['curr_y'] = curr_y
    ctx['curr_yaw'] = hook_yaw