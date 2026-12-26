def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    if pts.ndim == 2 and pts.shape[0] > 0 and pts.shape[1] == 3:
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]

    if pts.ndim != 2 or pts.shape[0] < 10:
        res = robot.find_color('red')
        if res is not None:
            ctx['tool_xyz'] = np.array(res[0], dtype=float)
        else:
            ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
    else:
        med = np.median(pts, axis=0)
        dist_xy = np.hypot(pts[:, 0] - med[0], pts[:, 1] - med[1])
        dist_z = np.abs(pts[:, 2] - med[2])
        inliers = pts[(dist_xy < 0.28) & (dist_z < 0.12)]
        if inliers.shape[0] >= 15:
            pts = inliers

        zs = pts[:, 2]
        z_lo = float(np.min(zs))
        z_hi = float(np.max(zs))
        if z_hi - z_lo > 0.004 and zs.shape[0] >= 20:
            n_bins = max(5, int(math.ceil((z_hi - z_lo) / 0.002)))
            counts, edges = np.histogram(zs, bins=n_bins, range=(z_lo, z_hi))
            max_cnt = int(np.max(counts))
            thresh = max(5, int(0.20 * max_cnt))
            dense_idx = np.where(counts >= thresh)[0]
            if dense_idx.size > 0:
                best_idx = int(dense_idx[-1])
                z_peak = 0.5 * (edges[best_idx] + edges[best_idx + 1])
                slice_z = zs[(zs >= z_peak - 0.005) & (zs <= z_peak + 0.005)]
                z_top = float(np.median(slice_z)) if slice_z.size > 0 else float(z_peak)
            else:
                z_top = float(np.percentile(zs, 98))
        else:
            z_top = float(np.percentile(zs, 98))

        tool_z = z_top - 0.025

        top = pts[(pts[:, 2] >= z_top - 0.015) & (pts[:, 2] <= z_top + 0.008)]
        if top.shape[0] < 20:
            top = pts[(pts[:, 2] >= z_top - 0.055) & (pts[:, 2] <= z_top + 0.012)]
        if top.shape[0] < 10:
            top = pts

        xy = top[:, :2]
        if xy.shape[0] > 80:
            mxy = np.median(xy, axis=0)
            d = np.hypot(xy[:, 0] - mxy[0], xy[:, 1] - mxy[1])
            keep = d < 0.24
            if int(np.sum(keep)) >= 30:
                xy = xy[keep]

        x0 = float(np.percentile(xy[:, 0], 1.0))
        x1 = float(np.percentile(xy[:, 0], 99.0))
        y0 = float(np.percentile(xy[:, 1], 1.0))
        y1 = float(np.percentile(xy[:, 1], 99.0))

        seed_a = (0.5 * (x0 + (x1 - 0.20)), 0.5 * ((y0 + 0.025) + (y1 - 0.10)))
        seed_b = (float(np.median(xy[:, 0])) - 0.1375, float(np.median(xy[:, 1])) - 0.0094)

        def refine_pose(cand_xy, seeds, offsets):
            best_sc = -1
            tx_list = []
            ty_list = []
            for seed_x, seed_y in seeds:
                for dx in offsets:
                    tx = seed_x + float(dx)
                    u = cand_xy[:, 0] - tx
                    in_x = (u >= 0.0) & (u <= 0.20)
                    if not np.any(in_x):
                        continue
                    u_s = u[in_x]
                    y_s = cand_xy[in_x, 1]
                    is_hook_x = u_s >= 0.15
                    for dy in offsets:
                        ty = seed_y + float(dy)
                        v = y_s - ty
                        sc = int(np.sum((v >= -0.025) & (v <= 0.10) & (is_hook_x | (v <= 0.025))))
                        if sc > best_sc:
                            best_sc = sc
                            tx_list = [tx]
                            ty_list = [ty]
                        elif sc == best_sc:
                            tx_list.append(tx)
                            ty_list.append(ty)
            if tx_list:
                return float(np.mean(tx_list)), float(np.mean(ty_list))
            return seeds[0][0], seeds[0][1]

        xy_c = xy[::max(1, xy.shape[0] // 400)]
        best_tx, best_ty = refine_pose(xy_c, (seed_a, seed_b), np.linspace(-0.05, 0.05, 21))

        xy_m = xy[::max(1, xy.shape[0] // 1000)]
        best_tx, best_ty = refine_pose(xy_m, ((best_tx, best_ty),), np.linspace(-0.008, 0.008, 9))

        xy_f = xy[::max(1, xy.shape[0] // 2000)]
        tool_x, tool_y = refine_pose(xy_f, ((best_tx, best_ty),), np.linspace(-0.003, 0.003, 13))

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
    grasped = False

    robot.open()
    for dx in (0.03, 0.04, 0.05, 0.025, 0.06, 0.07):
        cand_x = tx + dx
        if robot.move([cand_x, grasp_y, lift_z], 0.0):
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                grasped = True
                break
            robot.move([cand_x, grasp_y, lift_z], 0.0)
    if not grasped:
        for dx in (0.03, 0.05, 0.07):
            cand_x = tx + dx
            if robot.move([cand_x, grasp_y, grasp_z + 0.005], 0.0):
                grasp_dx = dx
                grasp_z = grasp_z + 0.005
                break
    robot.close()

    chosen_lift_z = lift_z
    for lz in (lift_z, tz + 0.085, tz + 0.075):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            chosen_lift_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    curr_x = float(ctx.get('grasp_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    curr_y = float(ctx.get('grasp_y', ctx['tool_xyz'][1]))

    hook_y_center = cy - hook_dy
    y_dir = -1.0 if hook_y_center > base_y else 1.0
    y_candidates = (hook_y_center, hook_y_center + y_dir * 0.010)

    hook_x = None
    hook_y = hook_y_center
    chosen_lift_z = lift_z

    for cand_y in y_candidates:
        if hook_x is not None:
            break
        for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
            cand_x = cx + 0.02 + margin - hook_dx_inner
            if math.hypot(cand_x - base_x, cand_y - base_y) > 0.88:
                continue
            ok_lift = False
            for lz in (lift_z, tz + 0.085, tz + 0.072):
                if robot.move([cand_x, cand_y, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
                mid_x = 0.5 * (curr_x + cand_x)
                mid_y = 0.5 * (curr_y + cand_y)
                if robot.move([mid_x, mid_y, lz], 0.0):
                    curr_x = mid_x
                    curr_y = mid_y
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        chosen_lift_z = lz
                        ok_lift = True
                        break
            if ok_lift:
                curr_x = cand_x
                curr_y = cand_y
                if robot.move([cand_x, cand_y, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = cand_y
                    break
                robot.move([cand_x, cand_y, chosen_lift_z], 0.0)

    if hook_x is None:
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['lift_z'] = chosen_lift_z


def pull(robot, ctx):
    if ctx.get('cube_xyz') is None:
        return
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    hook_dy = ctx['hook_dy']
    tz = float(ctx['tool_xyz'][2])

    max_attempts = 3
    for attempt in range(max_attempts):
        cube_y = hook_y + hook_dy
        desired_dist = 0.42
        dy_base = abs(cube_y - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.15
        target_cx = max(target_cx, -0.35)
        target_x = max(-0.42, target_cx + 0.02 - hook_dx_inner)
        if target_x > hook_x:
            target_x = hook_x

        dist_x = hook_x - target_x
        steps = max(1, int(math.ceil(dist_x / 0.04)))
        curr_x = hook_x
        for i in range(1, steps + 1):
            nx = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx, hook_y, down_z], 0.0):
                curr_x = nx
            else:
                mid_x = 0.5 * (curr_x + nx)
                if robot.move([mid_x, hook_y, down_z], 0.0):
                    curr_x = mid_x
                break

        for lz in (lift_z, tz + 0.085, tz + 0.075):
            if robot.move([curr_x, hook_y, lz], 0.0):
                lift_z = lz
                break
        robot.move([curr_x, hook_y - 0.10, lift_z], 0.0)

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        ctx['cube_xyz'] = np.array(new_cube_xyz, dtype=float)
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == max_attempts - 1:
            break

        hook_y = ncy - hook_dy
        placed = False
        for margin in (0.025, 0.015, 0.008):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            if robot.move([cand_x, hook_y, lift_z], 0.0) and robot.move([cand_x, hook_y, down_z], 0.0):
                hook_x = cand_x
                placed = True
                break
        if not placed:
            break