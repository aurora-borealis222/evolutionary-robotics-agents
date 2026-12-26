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
    lift_z = tz + 0.10
    chosen_lift_z = lift_z
    grasped = False

    robot.open()
    for dx in (0.025, 0.03, 0.04, 0.05):
        cand_x = tx + dx
        ok_lift = False
        for lz in (lift_z, tz + 0.08):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                ok_lift = True
                break
        if ok_lift:
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                grasped = True
                break
            robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)

    if not grasped:
        robot.move([tx + grasp_dx, grasp_y, grasp_z], 0.0)

    robot.close()
    if robot.move([tx + grasp_dx, grasp_y, chosen_lift_z], 0.0):
        cur_z = chosen_lift_z
    else:
        cur_z = grasp_z

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.060
    ctx['down_z'] = tz + 0.008
    ctx['cur_xyz'] = [tx + grasp_dx, grasp_y, cur_z]
    ctx['cur_yaw'] = 0.0


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        ctx['hook_x'] = None
        return

    base_x = -0.615
    base_y = 0.0
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    hook_dx_inner = ctx['hook_dx_inner']
    hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    cur_xyz = list(ctx.get('cur_xyz', [cx - 0.15, cy, lift_z]))
    cur_yaw = float(ctx.get('cur_yaw', 0.0))

    phi = math.atan2(cy - base_y, cx - base_x)
    alpha = math.atan2(hook_dy, max(0.02, hook_dx_inner - 0.03))

    raw_cands = [
        (phi, (0.022, 0.014, 0.006)),
        (phi - 0.5 * alpha, (0.018, 0.010, 0.004)),
        (phi - alpha, (0.018, 0.010, 0.002)),
        (0.0, (0.018, 0.010, 0.004)),
    ]
    cands = []
    for th, margins in raw_cands:
        dup = False
        for prev_th, prev_m in cands:
            if abs(th - prev_th) < 0.04:
                dup = True
                break
        if not dup:
            cands.append((th, margins))

    hook_x = None
    hook_y = None
    hook_yaw = 0.0
    chosen_lift_z = lift_z

    for theta, margins in cands:
        half_x = 0.02 * (abs(math.cos(cube_yaw - theta)) + abs(math.sin(cube_yaw - theta)))
        c_th = math.cos(theta)
        s_th = math.sin(theta)
        for margin in margins:
            lx_cube = hook_dx_inner - half_x - margin
            ly_cube = hook_dy
            px = cx - (lx_cube * c_th - ly_cube * s_th)
            py = cy - (lx_cube * s_th + ly_cube * c_th)

            for lz in (lift_z, tz + 0.075):
                at_target = False
                if robot.move([px, py, lz], theta):
                    cur_xyz = [px, py, lz]
                    cur_yaw = theta
                    at_target = True
                elif math.hypot(px - cur_xyz[0], py - cur_xyz[1]) > 0.15:
                    mx = 0.5 * (cur_xyz[0] + px)
                    my = 0.5 * (cur_xyz[1] + py)
                    myaw = cur_yaw + 0.5 * (theta - cur_yaw)
                    if robot.move([mx, my, lz], myaw):
                        cur_xyz = [mx, my, lz]
                        cur_yaw = myaw
                        if robot.move([px, py, lz], theta):
                            cur_xyz = [px, py, lz]
                            cur_yaw = theta
                            at_target = True

                if at_target:
                    if robot.move([px, py, down_z], theta):
                        hook_x = px
                        hook_y = py
                        hook_yaw = theta
                        chosen_lift_z = lz
                        cur_xyz = [px, py, down_z]
                        cur_yaw = theta
                        break
                    if robot.move([px, py, lz], theta):
                        cur_xyz = [px, py, lz]
                        cur_yaw = theta

            if hook_x is not None:
                break
        if hook_x is not None:
            break

    if hook_x is None:
        theta = phi - alpha
        c_th = math.cos(theta)
        s_th = math.sin(theta)
        lx_cube = hook_dx_inner - 0.024 - 0.008
        px = cx - (lx_cube * c_th - hook_dy * s_th)
        py = cy - (lx_cube * s_th + hook_dy * c_th)
        if robot.move([px, py, down_z], theta):
            hook_x = px
            hook_y = py
            hook_yaw = theta
            cur_xyz = [px, py, down_z]
            cur_yaw = theta

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['lift_z'] = chosen_lift_z
    ctx['cur_xyz'] = cur_xyz
    ctx['cur_yaw'] = cur_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_dy = ctx['hook_dy']
    hook_x = ctx.get('hook_x')
    hook_y = ctx.get('hook_y')
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])
    cur_xyz = list(ctx.get('cur_xyz', [0.0, 0.0, down_z]))
    cur_yaw = float(ctx.get('cur_yaw', hook_yaw))

    if hook_x is None or hook_y is None:
        return

    cube_xyz = ctx['cube_xyz']
    cx_est = float(cube_xyz[0])
    cy_est = float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    desired_dist = 0.40
    alpha = math.atan2(hook_dy, max(0.02, hook_dx_inner - 0.03))

    for attempt in range(3):
        pull_angle = hook_yaw + math.pi - 0.06
        ux = math.cos(pull_angle)
        uy = math.sin(pull_angle)

        dx_cb = base_x - cx_est
        dy_cb = base_y - cy_est
        proj = dx_cb * ux + dy_cb * uy
        perp_sq = max(0.0, dx_cb * dx_cb + dy_cb * dy_cb - proj * proj)
        if perp_sq < desired_dist * desired_dist:
            target_d = max(0.0, proj - math.sqrt(desired_dist * desired_dist - perp_sq))
            target_d = min(target_d, 0.50)
        else:
            target_d = max(0.0, min(proj, 0.35))

        steps = max(1, int(math.ceil(target_d / 0.04)))
        curr_x = hook_x
        curr_y = hook_y
        prev_d = 0.0
        for i in range(1, steps + 1):
            d = target_d * (i / float(steps))
            nx = hook_x + d * ux
            ny = hook_y + d * uy
            if math.hypot(nx - base_x, ny - base_y) < 0.22 or nx < base_x + 0.16:
                break
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x = nx
                curr_y = ny
                prev_d = d
            else:
                hd = 0.5 * (prev_d + d)
                hx = hook_x + hd * ux
                hy = hook_y + hd * uy
                if math.hypot(hx - base_x, hy - base_y) >= 0.22 and hx >= base_x + 0.16:
                    if robot.move([hx, hy, down_z], hook_yaw):
                        curr_x = hx
                        curr_y = hy
                        prev_d = hd
                        continue
                break

        cur_xyz = [curr_x, curr_y, down_z]
        cur_yaw = hook_yaw

        if robot.move([curr_x, curr_y, lift_z], hook_yaw):
            cur_xyz = [curr_x, curr_y, lift_z]

        dis_x = curr_x + 0.10 * math.sin(hook_yaw)
        dis_y = curr_y - 0.10 * math.cos(hook_yaw)
        if robot.move([dis_x, dis_y, cur_xyz[2]], hook_yaw):
            cur_xyz = [dis_x, dis_y, cur_xyz[2]]

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz, new_cube_yaw = res
        cx_est = float(new_cube_xyz[0])
        cy_est = float(new_cube_xyz[1])
        cube_yaw = float(new_cube_yaw)
        dist_from_base = math.hypot(cx_est - base_x, cy_est - base_y)
        if dist_from_base < 0.52 or attempt == 2:
            break

        phi = math.atan2(cy_est - base_y, cx_est - base_x)
        raw_cands = [
            (phi, (0.022, 0.014, 0.006)),
            (phi - 0.5 * alpha, (0.018, 0.010, 0.004)),
            (phi - alpha, (0.018, 0.010, 0.002)),
            (0.0, (0.018, 0.010, 0.004)),
        ]
        rehooked = False
        for theta, margins in raw_cands:
            half_x = 0.02 * (abs(math.cos(cube_yaw - theta)) + abs(math.sin(cube_yaw - theta)))
            c_th = math.cos(theta)
            s_th = math.sin(theta)
            for margin in margins:
                lx_cube = hook_dx_inner - half_x - margin
                px = cx_est - (lx_cube * c_th - hook_dy * s_th)
                py = cy_est - (lx_cube * s_th + hook_dy * c_th)
                for lz in (lift_z, tz + 0.075):
                    at_target = False
                    if robot.move([px, py, lz], theta):
                        cur_xyz = [px, py, lz]
                        cur_yaw = theta
                        at_target = True
                    elif math.hypot(px - cur_xyz[0], py - cur_xyz[1]) > 0.15:
                        mx = 0.5 * (cur_xyz[0] + px)
                        my = 0.5 * (cur_xyz[1] + py)
                        myaw = cur_yaw + 0.5 * (theta - cur_yaw)
                        if robot.move([mx, my, lz], myaw):
                            cur_xyz = [mx, my, lz]
                            cur_yaw = myaw
                            if robot.move([px, py, lz], theta):
                                cur_xyz = [px, py, lz]
                                cur_yaw = theta
                                at_target = True
                    if at_target:
                        if robot.move([px, py, down_z], theta):
                            hook_x = px
                            hook_y = py
                            hook_yaw = theta
                            lift_z = lz
                            cur_xyz = [px, py, down_z]
                            cur_yaw = theta
                            rehooked = True
                            break
                        if robot.move([px, py, lz], theta):
                            cur_xyz = [px, py, lz]
                            cur_yaw = theta
                if rehooked:
                    break
            if rehooked:
                break

        if not rehooked:
            break

    ctx['cur_xyz'] = cur_xyz
    ctx['cur_yaw'] = cur_yaw