def tool_to_world(tool_xyz, tool_yaw, local_xy):
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    lx = float(local_xy[0])
    ly = float(local_xy[1])
    return np.array([
        tool_xyz[0] + lx * c - ly * s,
        tool_xyz[1] + lx * s + ly * c,
        tool_xyz[2],
    ], dtype=float)


def tcp_for_tool_point(target_xy, tcp_yaw, tool_local_xy, grasp_local_xy):
    c = math.cos(tcp_yaw)
    s = math.sin(tcp_yaw)
    dx = float(tool_local_xy[0] - grasp_local_xy[0])
    dy = float(tool_local_xy[1] - grasp_local_xy[1])
    return np.array([
        target_xy[0] - (dx * c - dy * s),
        target_xy[1] - (dx * s + dy * c),
    ], dtype=float)


def tool_l_loss(xy, tx, ty, theta):
    c = math.cos(theta)
    s = math.sin(theta)
    dx = xy[:, 0] - tx
    dy = xy[:, 1] - ty
    u = dx * c + dy * s
    v = -dx * s + dy * c
    du1 = np.maximum(0.0, np.maximum(-u, u - 0.2))
    dv1 = np.maximum(0.0, np.maximum(-0.025 - v, v - 0.025))
    d1 = du1 * du1 + dv1 * dv1
    du2 = np.maximum(0.0, np.maximum(0.15 - u, u - 0.2))
    dv2 = np.maximum(0.0, np.maximum(-v, v - 0.1))
    d2 = du2 * du2 + dv2 * dv2
    dmin = np.minimum(d1, d2)
    return float(np.mean(np.minimum(dmin, 0.02 * 0.02)))


def origin_from_bbox(xy, theta):
    c = math.cos(theta)
    s = math.sin(theta)
    u = xy[:, 0] * c + xy[:, 1] * s
    v = -xy[:, 0] * s + xy[:, 1] * c
    if len(xy) >= 200:
        u_min = float(np.percentile(u, 0.5))
        u_max = float(np.percentile(u, 99.5))
        v_min = float(np.percentile(v, 0.5))
        v_max = float(np.percentile(v, 99.5))
    else:
        u_min = float(np.min(u))
        u_max = float(np.max(u))
        v_min = float(np.min(v))
        v_max = float(np.max(v))
    u0 = 0.5 * (u_min + (u_max - 0.2))
    v0 = 0.5 * ((v_min + 0.025) + (v_max - 0.1))
    tx = u0 * c - v0 * s
    ty = u0 * s + v0 * c
    area = (u_max - u_min) * (v_max - v_min)
    return tx, ty, u0, v0, area


def refine_origin(xy, theta, u0_bb, v0_bb, half_span, steps):
    c = math.cos(theta)
    s = math.sin(theta)
    offsets = np.linspace(-half_span, half_span, steps)
    best_score = float('inf')
    best_u0 = u0_bb
    best_v0 = v0_bb
    for du in offsets:
        u0 = u0_bb + float(du)
        for dv in offsets:
            v0 = v0_bb + float(dv)
            tx = u0 * c - v0 * s
            ty = u0 * s + v0 * c
            loss = tool_l_loss(xy, tx, ty, theta)
            tie = 1e-4 * (du * du + dv * dv)
            score = loss + tie
            if score < best_score:
                best_score = score
                best_u0 = u0
                best_v0 = v0
    tx = best_u0 * c - best_v0 * s
    ty = best_u0 * s + best_v0 * c
    return tx, ty, best_u0, best_v0, best_score


def move_checked(robot, xyz, yaw):
    res = robot.move(np.asarray(xyz, dtype=float), float(yaw))
    return res is not False


def hook_at_cube(robot, ctx, cube_xy, z_travel, z_work):
    base_xy = ctx['base_xy']
    grasp_local = ctx['grasp_local']
    vec = cube_xy - base_xy
    dist = float(np.linalg.norm(vec))
    if dist < 1e-6:
        return False
    u_dir = vec / dist
    pull_yaw = math.atan2(u_dir[1], u_dir[0])
    candidates = [
        (0.12, 0.042, 0.0625, z_work),
        (0.08, 0.042, 0.0625, z_work),
        (0.0, 0.042, 0.0625, z_work),
        (0.0, 0.036, 0.0625, z_work),
        (0.0, 0.032, 0.0625, z_work),
        (0.0, 0.032, 0.058, z_work),
        (0.0, 0.034, 0.0625, z_work + 0.004),
    ]
    for yaw_off, behind, pocket_y, zw in candidates:
        hook_yaw = math.atan2(math.sin(pull_yaw + yaw_off), math.cos(pull_yaw + yaw_off))
        tool_local = (0.15 - behind, pocket_y)
        tcp_xy = tcp_for_tool_point(cube_xy, hook_yaw, tool_local, grasp_local)
        if not move_checked(robot, [tcp_xy[0], tcp_xy[1], z_travel], hook_yaw):
            continue
        if not move_checked(robot, [tcp_xy[0], tcp_xy[1], zw], hook_yaw):
            continue
        ctx['hook_tcp_xy'] = tcp_xy
        ctx['hook_yaw'] = hook_yaw
        ctx['pull_dir'] = -u_dir
        ctx['hook_cube_dist'] = dist
        ctx['z_work'] = zw
        ctx['z_travel'] = z_travel
        return True
    return False


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise ValueError('blue cube not found')
    cube_xyz = np.array(cube_res[0], dtype=float)
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = float(cube_res[1])
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)

    pts = np.asarray(robot.color_points('red'), dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 10:
        raise ValueError('insufficient red points')
    z_top = float(np.percentile(pts[:, 2], 98))
    pts = pts[pts[:, 2] > z_top - 0.045]
    xy = pts[:, :2]
    if len(xy) > 1500:
        step = max(1, len(xy) // 1500)
        xy = xy[::step]

    best_area = float('inf')
    best_th = 0.0
    for th in np.linspace(-math.pi / 2.0, math.pi / 2.0, 181):
        val = origin_from_bbox(xy, float(th))[4]
        if val < best_area:
            best_area = val
            best_th = float(th)

    best_quad_score = float('inf')
    best_quad_th = best_th
    for k in range(4):
        cand_th = math.atan2(math.sin(best_th + k * math.pi / 2.0),
                             math.cos(best_th + k * math.pi / 2.0))
        tx, ty, u0, v0, area = origin_from_bbox(xy, cand_th)
        loss = tool_l_loss(xy, tx, ty, cand_th)
        angle_pref = 1e-6 * abs(cand_th)
        score = loss + 1e-3 * area + angle_pref
        if score < best_quad_score:
            best_quad_score = score
            best_quad_th = cand_th

    coarse_th = best_quad_th
    best_score = float('inf')
    best_th = coarse_th
    for th in np.linspace(coarse_th - math.radians(5.0),
                          coarse_th + math.radians(5.0), 41):
        th_f = float(th)
        tx, ty, u0, v0, area = origin_from_bbox(xy, th_f)
        loss = tool_l_loss(xy, tx, ty, th_f)
        score = loss + 1e-3 * area
        if score < best_score:
            best_score = score
            best_th = th_f

    fine_center = best_th
    best_score = float('inf')
    best_th = fine_center
    for th in np.linspace(fine_center - math.radians(0.6),
                          fine_center + math.radians(0.6), 25):
        th_f = float(th)
        tx, ty, u0, v0, area = origin_from_bbox(xy, th_f)
        loss = tool_l_loss(xy, tx, ty, th_f)
        score = loss + 1e-3 * area
        if score < best_score:
            best_score = score
            best_th = th_f

    best_th = math.atan2(math.sin(best_th), math.cos(best_th))
    tx0, ty0, u0_bb, v0_bb, area0 = origin_from_bbox(xy, best_th)
    tx1, ty1, u0_1, v0_1, sc1 = refine_origin(xy, best_th, u0_bb, v0_bb, 0.008, 9)
    tx2, ty2, u0_2, v0_2, sc2 = refine_origin(xy, best_th, u0_1, v0_1, 0.002, 5)

    ctx['tool_xyz'] = np.array([tx2, ty2, 0.025], dtype=float)
    ctx['tool_yaw'] = float(best_th)


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = ctx['tool_yaw']
    z_travel = 0.12
    z_grasp = 0.025
    robot.open()
    for gx in [0.035, 0.045, 0.055]:
        grasp_pt = tool_to_world(tool_xyz, tool_yaw, (gx, 0.0))
        if not move_checked(robot, [grasp_pt[0], grasp_pt[1], z_travel], tool_yaw):
            continue
        if not move_checked(robot, [grasp_pt[0], grasp_pt[1], z_grasp], tool_yaw):
            continue
        robot.close()
        move_checked(robot, [grasp_pt[0], grasp_pt[1], z_travel], tool_yaw)
        ctx['grasp_local'] = (gx, 0.0)
        ctx['z_travel'] = z_travel
        return
    raise RuntimeError('failed to grasp tool')


def hook(robot, ctx):
    cube_xy = ctx['cube_xyz'][:2]
    z_travel = ctx.get('z_travel', 0.12)
    z_work = 0.029
    ok = hook_at_cube(robot, ctx, cube_xy, z_travel, z_work)
    if not ok:
        raise RuntimeError('failed to hook cube')


def pull(robot, ctx):
    base_xy = ctx['base_xy']
    z_travel = ctx.get('z_travel', 0.12)
    for attempt in range(3):
        cur_xy = ctx['hook_tcp_xy'].copy()
        hook_yaw = ctx['hook_yaw']
        pull_dir = ctx['pull_dir']
        z_work = ctx['z_work']
        cube_dist = ctx['hook_cube_dist']

        target_cube_dist = 0.45
        pull_dist = max(0.25, cube_dist - target_cube_dist + 0.03)
        cur_tcp_dist = float(np.linalg.norm(cur_xy - base_xy))
        max_pull = max(0.0, cur_tcp_dist - 0.35)
        pull_dist = min(pull_dist, max_pull)
        if pull_dist < 0.02:
            pull_dist = max(0.0, cur_tcp_dist - 0.30)

        step_len = 0.06
        num_steps = max(1, int(math.ceil(pull_dist / step_len)))
        for idx in range(1, num_steps + 1):
            frac = float(idx) / float(num_steps)
            next_xy = ctx['hook_tcp_xy'] + pull_dir * (pull_dist * frac)
            if not move_checked(robot, [next_xy[0], next_xy[1], z_work], hook_yaw):
                break
            cur_xy = next_xy

        back_xy = cur_xy + pull_dir * 0.04
        if not move_checked(robot, [back_xy[0], back_xy[1], z_travel], hook_yaw):
            move_checked(robot, [cur_xy[0], cur_xy[1], z_travel], hook_yaw)

        blue_res = robot.find_color('blue')
        if blue_res is None:
            return
        new_cube_xyz = np.array(blue_res[0], dtype=float)
        ctx['cube_xyz'] = new_cube_xyz
        new_dist = float(np.linalg.norm(new_cube_xyz[:2] - base_xy))
        if new_dist < 0.55:
            return
        if attempt < 2:
            if not hook_at_cube(robot, ctx, new_cube_xyz[:2], z_travel, 0.029):
                return