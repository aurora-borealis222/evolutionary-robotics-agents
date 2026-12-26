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
    for dx in (0.02, 0.025, 0.03, 0.04, 0.05):
        cand_x = tx + dx
        ok_above = False
        for lz in (tz + 0.10, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                ok_above = True
                break
        if not ok_above:
            continue
        for gz in (tz, tz + 0.004, tz - 0.003):
            if robot.move([cand_x, grasp_y, gz], 0.0):
                grasp_dx = dx
                grasp_z = gz
                grasped = True
                break
        if grasped:
            break
        robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)

    robot.close()

    final_z = grasp_z
    for lz in (tz + 0.10, tz + 0.08, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            final_z = lz
            chosen_lift_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['tz'] = tz
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = tz + 0.008
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.062
    ctx['curr_tcp'] = np.array([tx + grasp_dx, grasp_y, final_z], dtype=float)
    ctx['curr_yaw'] = 0.0


def hook(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = float(ctx['hook_dx_inner'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx.get('tz', ctx['tool_xyz'][2]))
    down_z_default = float(ctx['down_z'])
    curr_tcp = np.array(ctx.get('curr_tcp', [ctx['tool_xyz'][0] + ctx['grasp_dx'], ctx['tool_xyz'][1], lift_z]), dtype=float)
    curr_yaw = float(ctx.get('curr_yaw', 0.0))

    def clamp_yaw(val):
        return max(-1.25, min(1.25, val))

    def move_to_above(tx, ty, lz, yaw):
        if robot.move([tx, ty, lz], yaw):
            return True
        if abs(yaw - curr_yaw) > 0.08:
            if robot.move([float(curr_tcp[0]), float(curr_tcp[1]), lz], yaw):
                if robot.move([tx, ty, lz], yaw):
                    return True
        mid_x = 0.5 * (float(curr_tcp[0]) + tx)
        mid_y = 0.5 * (float(curr_tcp[1]) + ty)
        mid_yaw = 0.5 * (curr_yaw + yaw)
        if robot.move([mid_x, mid_y, lz], mid_yaw):
            if robot.move([tx, ty, lz], yaw):
                return True
        return False

    alpha = math.atan2(cy - base_y, cx - base_x)
    phi = math.atan2(0.062, max(0.04, hook_dx_inner - 0.04))
    theta_opt = clamp_yaw(alpha - phi)
    alpha_c = clamp_yaw(alpha)
    mid_theta = clamp_yaw(0.5 * (alpha + theta_opt))

    est_tcp_zero_dist = math.hypot(cx + 0.04 - hook_dx_inner - base_x, cy - 0.062 - base_y)
    if est_tcp_zero_dist < 0.72:
        raw_yaws = [0.0, theta_opt, mid_theta, alpha_c, clamp_yaw(theta_opt - 0.25), clamp_yaw(theta_opt + 0.25)]
    else:
        raw_yaws = [theta_opt, mid_theta, alpha_c, 0.0, clamp_yaw(theta_opt - 0.25), clamp_yaw(theta_opt + 0.25)]

    yaw_cands = []
    for yw in raw_yaws:
        if all(abs(yw - prev) > 0.06 for prev in yaw_cands):
            yaw_cands.append(yw)

    chosen = None
    for yw in yaw_cands:
        ux = math.cos(yw)
        uy = math.sin(yw)
        vx = -uy
        vy = ux
        half_cube = 0.02 * (abs(ux) + abs(uy))
        min_dy = 0.025 + half_cube + 0.004
        dy_cands = [max(min_dy, 0.062), max(min_dy, 0.056), 0.070]
        dedup_dys = []
        for dy in dy_cands:
            if all(abs(dy - prev) > 0.003 for prev in dedup_dys):
                dedup_dys.append(dy)

        for margin in (0.022, 0.012, 0.004):
            for dy in dedup_dys:
                along = half_cube + margin - hook_dx_inner
                tcp_x = cx + along * ux - dy * vx
                tcp_y = cy + along * uy - dy * vy
                if math.hypot(tcp_x - base_x, tcp_y - base_y) > 0.90:
                    continue

                reached_lz = None
                for lz in (lift_z, tz + 0.08, tz + 0.065):
                    if move_to_above(tcp_x, tcp_y, lz, yw):
                        reached_lz = lz
                        curr_tcp = np.array([tcp_x, tcp_y, lz], dtype=float)
                        curr_yaw = yw
                        break
                if reached_lz is None:
                    continue

                for dz in (down_z_default, tz + 0.012, tz + 0.004):
                    if robot.move([tcp_x, tcp_y, dz], yw):
                        chosen = (tcp_x, tcp_y, dz, reached_lz, yw, dy, margin)
                        curr_tcp = np.array([tcp_x, tcp_y, dz], dtype=float)
                        curr_yaw = yw
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break

    if chosen is None:
        yw = theta_opt
        ux = math.cos(yw)
        uy = math.sin(yw)
        vx = -uy
        vy = ux
        half_cube = 0.02 * (abs(ux) + abs(uy))
        dy = max(0.025 + half_cube + 0.004, 0.062)
        along = half_cube + 0.015 - hook_dx_inner
        tcp_x = cx + along * ux - dy * vx
        tcp_y = cy + along * uy - dy * vy
        robot.move([tcp_x, tcp_y, down_z_default], yw)
        chosen = (tcp_x, tcp_y, down_z_default, lift_z, yw, dy, 0.015)
        curr_tcp = np.array([tcp_x, tcp_y, down_z_default], dtype=float)
        curr_yaw = yw

    ctx['hook_x'] = chosen[0]
    ctx['hook_y'] = chosen[1]
    ctx['down_z'] = chosen[2]
    ctx['lift_z'] = chosen[3]
    ctx['hook_yaw'] = chosen[4]
    ctx['hook_dy'] = chosen[5]
    ctx['hook_margin'] = chosen[6]
    ctx['curr_tcp'] = curr_tcp
    ctx['curr_yaw'] = curr_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    tz = float(ctx.get('tz', ctx['tool_xyz'][2]))

    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_dy = float(ctx.get('hook_dy', 0.062))
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    def clamp_yaw(val):
        return max(-1.25, min(1.25, val))

    for attempt in range(3):
        ux = math.cos(hook_yaw)
        uy = math.sin(hook_yaw)
        vx = -uy
        vy = ux

        d_closest = (cx - base_x) * ux + (cy - base_y) * uy
        pull_dist = min(max(0.18, d_closest), 0.46)
        chosen_d = pull_dist
        for k in range(1, int(math.ceil(pull_dist / 0.02)) + 1):
            d_test = min(pull_dist, k * 0.02)
            ex = cx - d_test * ux
            ey = cy - d_test * uy
            if math.hypot(ex - base_x, ey - base_y) <= 0.42 or ex <= -0.35:
                chosen_d = d_test
                break

        steps = max(1, int(math.ceil(chosen_d / 0.04)))
        curr_x = hook_x
        curr_y = hook_y
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x - chosen_d * frac * ux
            ny = hook_y - chosen_d * frac * uy
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x = nx
                curr_y = ny
            else:
                break

        retreat_z = lift_z
        for lz in (lift_z, tz + 0.08, tz + 0.065):
            if robot.move([curr_x, curr_y, lz], hook_yaw):
                retreat_z = lz
                break
        rx = curr_x - 0.08 * vx
        ry = curr_y - 0.08 * vy
        if robot.move([rx, ry, retreat_z], hook_yaw):
            curr_x = rx
            curr_y = ry

        ctx['curr_tcp'] = np.array([curr_x, curr_y, retreat_z], dtype=float)
        ctx['curr_yaw'] = hook_yaw

        res = robot.find_color('blue')
        if res is None:
            break
        ncx, ncy = float(res[0][0]), float(res[0][1])
        ctx['cube_xyz'] = np.array(res[0], dtype=float)
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        cx, cy = ncx, ncy
        alpha = math.atan2(cy - base_y, cx - base_x)
        phi = math.atan2(0.062, max(0.04, hook_dx_inner - 0.04))
        theta_opt = clamp_yaw(alpha - phi)
        yaw_cands = []
        for yw in (0.0, theta_opt, clamp_yaw(alpha)):
            if all(abs(yw - prev) > 0.06 for prev in yaw_cands):
                yaw_cands.append(yw)

        rehooked = False
        for yw in yaw_cands:
            tux = math.cos(yw)
            tuy = math.sin(yw)
            tvx = -tuy
            tvy = tux
            half_cube = 0.02 * (abs(tux) + abs(tuy))
            dy = max(0.025 + half_cube + 0.004, 0.062)
            for margin in (0.022, 0.012, 0.005):
                along = half_cube + margin - hook_dx_inner
                tx = cx + along * tux - dy * tvx
                ty = cy + along * tuy - dy * tvy
                if robot.move([tx, ty, retreat_z], yw):
                    for dz in (tz + 0.008, tz + 0.012, tz + 0.004):
                        if robot.move([tx, ty, dz], yw):
                            hook_x = tx
                            hook_y = ty
                            hook_yaw = yw
                            hook_dy = dy
                            down_z = dz
                            lift_z = retreat_z
                            rehooked = True
                            break
                if rehooked:
                    break
            if rehooked:
                break
        if not rehooked:
            break