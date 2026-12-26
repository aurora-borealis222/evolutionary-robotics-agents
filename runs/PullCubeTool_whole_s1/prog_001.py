def wrap_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def compute_hook_tcp(cx, cy, hook_dx_inner, hook_dy, back_dist, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    hx = cx + back_dist * c
    hy = cy + back_dist * s
    px = hx - (hook_dx_inner * c - hook_dy * s)
    py = hy - (hook_dx_inner * s + hook_dy * c)
    return px, py


def build_hook_candidates(cx, cy, cube_yaw, hook_dx_inner, base_x, base_y):
    dx_bc = base_x - cx
    dy_bc = base_y - cy
    dist_bc = math.hypot(dx_bc, dy_bc)
    if dist_bc < 1e-6:
        dx_bc, dy_bc, dist_bc = -1.0, 0.0, 1.0

    theta_base = math.atan2(dy_bc, dx_bc)
    ry_ref = 0.0625
    rx_eff = max(0.01, hook_dx_inner - 0.032)
    yaw_opt = wrap_angle(theta_base - math.atan2(-ry_ref, -rx_eff))

    raw_yaws = [
        0.0,
        yaw_opt,
        0.5 * yaw_opt,
        0.25 * yaw_opt,
        0.75 * yaw_opt,
        wrap_angle(yaw_opt - 0.2),
        wrap_angle(yaw_opt + 0.2),
    ]

    valid_yaws = []
    for y in raw_yaws:
        if abs(y) > 1.35:
            continue
        pull_dot = (-math.cos(y) * dx_bc - math.sin(y) * dy_bc) / dist_bc
        if pull_dot < 0.35:
            continue
        if all(abs(wrap_angle(y - prev)) >= 0.08 for prev in valid_yaws):
            valid_yaws.append(y)

    if not valid_yaws:
        valid_yaws = [0.0]

    yaw_scores = []
    dist_zero = None
    for y in valid_yaws:
        rel = cube_yaw - y
        cube_r = 0.02 * (abs(math.cos(rel)) + abs(math.sin(rel)))
        px, py = compute_hook_tcp(cx, cy, hook_dx_inner, 0.0625, cube_r + 0.020, y)
        td = math.hypot(px - base_x, py - base_y)
        if abs(y) < 1e-6:
            dist_zero = td
        yaw_scores.append((td, y, cube_r))

    yaw_scores.sort(key=lambda item: item[0])
    if dist_zero is not None and dist_zero < 0.72:
        zero_item = [item for item in yaw_scores if abs(item[1]) < 1e-6]
        other_items = [item for item in yaw_scores if abs(item[1]) >= 1e-6]
        yaw_scores = zero_item + other_items

    primary = []
    secondary = []
    for td, y, cube_r in yaw_scores:
        for margin in (0.022, 0.012):
            px, py = compute_hook_tcp(cx, cy, hook_dx_inner, 0.0625, cube_r + margin, y)
            primary.append((px, py, y, 0.0625, margin))
        for hook_dy in (0.0625, 0.072):
            for margin in (0.006, 0.002):
                px, py = compute_hook_tcp(cx, cy, hook_dx_inner, hook_dy, cube_r + margin, y)
                secondary.append((px, py, y, hook_dy, margin))
        px, py = compute_hook_tcp(cx, cy, hook_dx_inner, 0.072, cube_r + 0.012, y)
        secondary.append((px, py, y, 0.072, 0.012))

    return primary + secondary


def attempt_hook(robot, ctx, cx, cy, cube_yaw):
    base_x = -0.615
    base_y = 0.0
    tz = float(ctx['tool_xyz'][2])
    lift_z = float(ctx['lift_z'])
    down_z = float(ctx['down_z'])
    hook_dx_inner = float(ctx['hook_dx_inner'])
    cur_xyz = ctx.get('cur_xyz', [cx, cy, lift_z])
    cur_yaw = float(ctx.get('cur_yaw', 0.0))

    candidates = build_hook_candidates(cx, cy, cube_yaw, hook_dx_inner, base_x, base_y)
    lift_cands = [lift_z]
    for lz in (tz + 0.12, tz + 0.08):
        if all(abs(lz - prev) > 0.005 for prev in lift_cands):
            lift_cands.append(lz)

    for idx, (px, py, yaw, hook_dy, margin) in enumerate(candidates):
        reached_lift = False
        chosen_lz = lift_z
        for lz in lift_cands:
            if robot.move([px, py, lz], yaw):
                reached_lift = True
                chosen_lz = lz
                cur_xyz = [px, py, lz]
                cur_yaw = yaw
                break
            if idx < 2 and math.hypot(px - cur_xyz[0], py - cur_xyz[1]) > 0.18:
                mid_x = 0.5 * (cur_xyz[0] + px)
                mid_y = 0.5 * (cur_xyz[1] + py)
                mid_yaw = wrap_angle(cur_yaw + 0.5 * wrap_angle(yaw - cur_yaw))
                if robot.move([mid_x, mid_y, lz], mid_yaw):
                    cur_xyz = [mid_x, mid_y, lz]
                    cur_yaw = mid_yaw
                    if robot.move([px, py, lz], yaw):
                        reached_lift = True
                        chosen_lz = lz
                        cur_xyz = [px, py, lz]
                        cur_yaw = yaw
                        break
            break

        if reached_lift:
            if robot.move([px, py, down_z], yaw):
                ctx['hook_x'] = px
                ctx['hook_y'] = py
                ctx['hook_yaw'] = yaw
                ctx['hook_dy'] = hook_dy
                ctx['lift_z'] = chosen_lz
                ctx['cur_xyz'] = [px, py, down_z]
                ctx['cur_yaw'] = yaw
                return True
            if robot.move([px, py, chosen_lz], yaw):
                cur_xyz = [px, py, chosen_lz]
                cur_yaw = yaw

    ctx['cur_xyz'] = cur_xyz
    ctx['cur_yaw'] = cur_yaw
    return False


def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    z_top = float(np.percentile(pts[:, 2], 97))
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

    hook_pts = top[top[:, 1] > tool_y + 0.04]
    if len(hook_pts) >= 10:
        hx_min = float(np.percentile(hook_pts[:, 0], 1.0))
        hx_max = float(np.percentile(hook_pts[:, 0], 99.0))
        tool_x_hook = 0.5 * ((hx_min - 0.15) + (hx_max - 0.20))
        if (x_max - x_min) < 0.17:
            tool_x = tool_x_hook
        elif abs(tool_x - tool_x_hook) < 0.02:
            tool_x = 0.7 * tool_x + 0.3 * tool_x_hook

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
    far_cube = False
    if cube_xyz is not None:
        far_cube = math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y) > 0.77

    if far_cube:
        dx_cands = (0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08)
    else:
        dx_cands = (0.03, 0.035, 0.04, 0.025, 0.05, 0.06, 0.07, 0.08)

    grasp_dx = dx_cands[0]
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10

    robot.open()
    grasped = False
    for dx in dx_cands:
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.12, tz + 0.08):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                    grasp_dx = dx
                    lift_z = lz
                    grasped = True
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
                break
        if grasped:
            break

    robot.close()
    if robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0):
        ctx['cur_xyz'] = [tx + grasp_dx, grasp_y, lift_z]
    else:
        ctx['cur_xyz'] = [tx + grasp_dx, grasp_y, grasp_z]
    ctx['cur_yaw'] = 0.0

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is None:
        return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    if not attempt_hook(robot, ctx, cx, cy, cube_yaw):
        hook_dx_inner = float(ctx['hook_dx_inner'])
        hook_dy = float(ctx['hook_dy'])
        down_z = float(ctx['down_z'])
        px, py = compute_hook_tcp(cx, cy, hook_dx_inner, hook_dy, 0.032, 0.0)
        robot.move([px, py, down_z], 0.0)
        ctx['hook_x'] = px
        ctx['hook_y'] = py
        ctx['hook_yaw'] = 0.0
        ctx['cur_xyz'] = [px, py, down_z]
        ctx['cur_yaw'] = 0.0


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    desired_dist = 0.42
    hook_dx_inner = float(ctx['hook_dx_inner'])
    down_z = float(ctx['down_z'])

    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is None:
        return
    cur_cx = float(cube_xyz[0])
    cur_cy = float(cube_xyz[1])

    for attempt in range(3):
        hook_x = float(ctx['hook_x'])
        hook_y = float(ctx['hook_y'])
        hook_yaw = float(ctx.get('hook_yaw', 0.0))
        lift_z = float(ctx['lift_z'])

        dir_x = -math.cos(hook_yaw)
        dir_y = -math.sin(hook_yaw)

        bx = cur_cx - base_x
        by = cur_cy - base_y
        s_closest = -(bx * dir_x + by * dir_y)
        if s_closest < 0.0:
            s_closest = 0.0
        d_min_sq = (bx * bx + by * by) - s_closest * s_closest
        if d_min_sq < desired_dist * desired_dist:
            s_target = s_closest - math.sqrt(desired_dist * desired_dist - d_min_sq)
            if s_target < 0.0:
                s_target = 0.0
        else:
            s_target = s_closest

        steps = max(1, int(math.ceil(s_target / 0.05)))
        curr_s = 0.0
        curr_x = hook_x
        curr_y = hook_y
        for i in range(1, steps + 1):
            ns = s_target * (i / float(steps))
            nx = hook_x + ns * dir_x
            ny = hook_y + ns * dir_y
            if math.hypot(nx - base_x, ny - base_y) < 0.26:
                break
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_s = ns
                curr_x = nx
                curr_y = ny
            else:
                hs = 0.5 * (curr_s + ns)
                hx = hook_x + hs * dir_x
                hy = hook_y + hs * dir_y
                if math.hypot(hx - base_x, hy - base_y) >= 0.26 and robot.move([hx, hy, down_z], hook_yaw):
                    curr_s = hs
                    curr_x = hx
                    curr_y = hy
                break

        robot.move([curr_x, curr_y, lift_z], hook_yaw)
        ctx['cur_xyz'] = [curr_x, curr_y, lift_z]
        ctx['cur_yaw'] = hook_yaw

        retract_x = curr_x + 0.10 * math.sin(hook_yaw)
        retract_y = curr_y - 0.10 * math.cos(hook_yaw)
        if robot.move([retract_x, retract_y, lift_z], hook_yaw):
            ctx['cur_xyz'] = [retract_x, retract_y, lift_z]
        elif robot.move([curr_x + 0.08 * math.cos(hook_yaw), curr_y + 0.08 * math.sin(hook_yaw), lift_z], hook_yaw):
            ctx['cur_xyz'] = [curr_x + 0.08 * math.cos(hook_yaw), curr_y + 0.08 * math.sin(hook_yaw), lift_z]
        elif robot.move([curr_x, curr_y - 0.10, lift_z], 0.0):
            ctx['cur_xyz'] = [curr_x, curr_y - 0.10, lift_z]
            ctx['cur_yaw'] = 0.0

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        cur_cx = ncx
        cur_cy = ncy
        if not attempt_hook(robot, ctx, ncx, ncy, float(new_cube_yaw)):
            break