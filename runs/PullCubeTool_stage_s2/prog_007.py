def perceive(robot, ctx):
    pts_raw = robot.color_points('red')
    pts = np.empty((0, 3), dtype=float)
    if pts_raw is not None:
        arr = np.asarray(pts_raw, dtype=float)
        if arr.size > 0:
            if arr.ndim == 1 and arr.size % 3 == 0:
                arr = arr.reshape(-1, 3)
            if arr.ndim == 2 and arr.shape[1] == 3:
                mask = np.isfinite(arr).all(axis=1)
                pts = arr[mask]

    if len(pts) < 10:
        res = robot.find_color('red')
        if res is not None:
            r_xyz, r_yaw = res
            ctx['tool_xyz'] = np.array(
                [float(r_xyz[0]) - 0.1, float(r_xyz[1]) - 0.0375, float(r_xyz[2])],
                dtype=float,
            )
            ctx['tool_yaw'] = 0.0
        else:
            ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
            ctx['tool_yaw'] = 0.0
    else:
        cell_xy = np.floor(pts[:, :2] / 0.04).astype(int)
        unique_cells, counts = np.unique(cell_xy, axis=0, return_counts=True)
        best_idx = int(np.argmax(counts))
        seed_xy = (unique_cells[best_idx] + 0.5) * 0.04
        d_xy = np.hypot(pts[:, 0] - seed_xy[0], pts[:, 1] - seed_xy[1])
        cluster = pts[d_xy <= 0.26]
        if len(cluster) >= 10:
            pts = cluster
            center_xy = np.median(pts[:, :2], axis=0)
            d_xy2 = np.hypot(pts[:, 0] - center_xy[0], pts[:, 1] - center_xy[1])
            cluster2 = pts[d_xy2 <= 0.2]
            if len(cluster2) >= 10:
                pts = cluster2

        z_med = float(np.median(pts[:, 2]))
        z_cluster = pts[np.abs(pts[:, 2] - z_med) <= 0.08]
        if len(z_cluster) >= 10:
            pts = z_cluster

        z_vals = pts[:, 2]
        z_hi_ref = float(np.percentile(z_vals, 99.0))
        z_cand = z_vals[(z_vals >= z_hi_ref - 0.025) & (z_vals <= z_hi_ref + 0.01)]
        z_top = z_hi_ref
        if len(z_cand) >= 15:
            z_lo = float(np.min(z_cand))
            z_hi = float(np.max(z_cand))
            if z_hi - z_lo > 0.004:
                nbins = max(3, int(math.ceil((z_hi - z_lo) / 0.002)))
                hist, edges = np.histogram(z_cand, bins=nbins, range=(z_lo, z_hi))
                if len(hist) >= 3:
                    win = hist[:-2] + hist[1:-1] + hist[2:]
                    best_w = int(np.argmax(win))
                    peak_z = 0.5 * (edges[best_w] + edges[best_w + 3])
                else:
                    best_b = int(np.argmax(hist))
                    peak_z = 0.5 * (edges[best_b] + edges[best_b + 1])
                near_peak = z_cand[np.abs(z_cand - peak_z) <= 0.005]
                if len(near_peak) >= 5:
                    z_top = float(np.median(near_peak))
                else:
                    z_top = float(peak_z)
            else:
                z_top = float(np.median(z_cand))

        hi_band = z_vals[(z_vals >= z_hi_ref - 0.008) & (z_vals <= z_hi_ref + 0.005)]
        if z_hi_ref - z_top > 0.01 and len(hi_band) >= 15:
            z_top = float(np.median(hi_band))

        tool_z = z_top - 0.025

        work = pts[(pts[:, 2] >= z_top - 0.042) & (pts[:, 2] <= z_top + 0.01)]
        if len(work) < 15:
            work = pts

        n_work = len(work)
        if n_work >= 100:
            p_lo, p_hi = (0.5, 99.5)
        elif n_work >= 20:
            p_lo, p_hi = (1.0, 99.0)
        else:
            p_lo, p_hi = (0.0, 100.0)

        x_min = float(np.percentile(work[:, 0], p_lo))
        x_max = float(np.percentile(work[:, 0], p_hi))
        y_min = float(np.percentile(work[:, 1], p_lo))
        y_max = float(np.percentile(work[:, 1], p_hi))

        tx_xmin = x_min
        tx_xmax = x_max - 0.2
        ty_ymin = y_min + 0.025
        ty_ymax = y_max - 0.1

        tool_x = 0.5 * (tx_xmin + tx_xmax)
        tool_y = 0.5 * (ty_ymin + ty_ymax)

        for iter_idx in range(3):
            hook_pts = work[work[:, 1] > tool_y + 0.045]
            if len(hook_pts) >= 5:
                hp = 1.5 if len(hook_pts) >= 25 else 5.0
                hx_min = float(np.percentile(hook_pts[:, 0], hp))
                tx_hook = hx_min - 0.15
                dab = abs(tx_xmin - tx_xmax)
                dac = abs(tx_xmin - tx_hook)
                dbc = abs(tx_xmax - tx_hook)
                if max(dab, dac, dbc) <= 0.012:
                    tool_x = 0.5 * (0.5 * (tx_xmin + tx_hook) + tx_xmax)
                elif dab <= dac and dab <= dbc:
                    tool_x = 0.5 * (tx_xmin + tx_xmax)
                elif dac <= dbc:
                    tool_x = 0.5 * (tx_xmin + tx_hook)
                else:
                    tool_x = 0.5 * (tx_xmax + tx_hook)
            else:
                tool_x = 0.5 * (tx_xmin + tx_xmax)

            handle_pts = work[work[:, 0] < tool_x + 0.13]
            if len(handle_pts) >= 10:
                yp = 1.0 if len(handle_pts) >= 40 else 3.0
                hy_min = float(np.percentile(handle_pts[:, 1], yp))
                hy_max = float(np.percentile(handle_pts[:, 1], 100.0 - yp))
                ty_hmin = hy_min + 0.025
                ty_hmax = hy_max - 0.025
                d_ab = abs(ty_hmin - ty_hmax)
                d_ac = abs(ty_hmin - ty_ymax)
                d_bc = abs(ty_hmax - ty_ymax)
                if max(d_ab, d_ac, d_bc) <= 0.012:
                    tool_y = 0.5 * (ty_hmin + 0.5 * (ty_hmax + ty_ymax))
                elif d_ab <= d_ac and d_ab <= d_bc:
                    tool_y = 0.5 * (ty_hmin + ty_hmax)
                elif d_ac <= d_bc:
                    tool_y = 0.5 * (ty_hmin + ty_ymax)
                else:
                    tool_y = 0.5 * (ty_hmax + ty_ymax)
            else:
                tool_y = 0.5 * (ty_ymin + ty_ymax)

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
    tx, ty, tz = (float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2]))
    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.1
    grasped = False

    robot.open()
    for dx in (0.03, 0.04, 0.05, 0.06, 0.07, 0.025):
        cand_x = tx + dx
        if robot.move([cand_x, grasp_y, lift_z], 0.0):
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                grasped = True
                break
            robot.move([cand_x, grasp_y, lift_z], 0.0)

    if not grasped:
        for lz in (tz + 0.08, tz + 0.065):
            for dx in (0.03, 0.04, 0.05, 0.06):
                cand_x = tx + dx
                if robot.move([cand_x, grasp_y, lz], 0.0) and robot.move([cand_x, grasp_y, grasp_z], 0.0):
                    grasp_dx = dx
                    lift_z = lz
                    grasped = True
                    break
            if grasped:
                break

    robot.close()
    for lz in (lift_z, tz + 0.08, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            lift_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_z'] = grasp_z
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.2 - grasp_dx
    ctx['hook_dy'] = 0.06
    ctx['down_z'] = grasp_z + 0.008


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    if cube_xyz is None:
        return
    cx, cy = (float(cube_xyz[0]), float(cube_xyz[1]))
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    cube_half_x = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))

    hook_dx_inner = ctx['hook_dx_inner']
    primary_hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])

    hook_x = None
    chosen_hook_y = cy - primary_hook_dy
    chosen_hook_dy = primary_hook_dy
    chosen_lift_z = lift_z

    offset_candidates = []
    for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
        offset_candidates.append(cube_half_x + margin)
    for margin in (0.008, 0.002):
        cand_off = 0.02 + margin
        if cand_off < cube_half_x:
            offset_candidates.append(cand_off)

    for cand_dy in (primary_hook_dy, 0.058, 0.065, 0.052):
        hook_y = cy - cand_dy
        for off_x in offset_candidates:
            cand_x = cx + off_x - hook_dx_inner
            ok_lift = False
            for lz in (lift_z, tz + 0.08, tz + 0.065, tz + 0.055):
                if robot.move([cand_x, hook_y, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
            if ok_lift:
                if robot.move([cand_x, hook_y, down_z], 0.0):
                    hook_x = cand_x
                    chosen_hook_y = hook_y
                    chosen_hook_dy = cand_dy
                    break
                robot.move([cand_x, hook_y, chosen_lift_z], 0.0)
        if hook_x is not None:
            break

    if hook_x is None:
        hook_x = cx + cube_half_x + 0.015 - hook_dx_inner
        robot.move([hook_x, chosen_hook_y, down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = chosen_hook_y
    ctx['hook_dy'] = chosen_hook_dy
    ctx['lift_z'] = chosen_lift_z


def pull(robot, ctx):
    if ctx.get('cube_xyz') is None or 'hook_x' not in ctx:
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

    for attempt in range(3):
        cube_y = hook_y + hook_dy
        desired_dist = 0.42
        dy_base = abs(cube_y - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.15
        target_cx = max(target_cx, -0.35)
        target_x = target_cx + 0.02 - hook_dx_inner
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
                break

        robot.move([curr_x, hook_y, lift_z], 0.0)
        if not robot.move([curr_x, hook_y - 0.1, lift_z], 0.0):
            if not robot.move([curr_x, hook_y - 0.06, lift_z], 0.0):
                robot.move([curr_x, hook_y + 0.12, lift_z], 0.0)

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = (float(new_cube_xyz[0]), float(new_cube_xyz[1]))
        ctx['cube_xyz'] = np.array(new_cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(new_cube_yaw)

        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        cube_half_x = 0.02 * (abs(math.cos(float(new_cube_yaw))) + abs(math.sin(float(new_cube_yaw))))
        rehooked = False
        for cand_dy in (0.06, 0.058, 0.065, 0.052):
            cand_y = ncy - cand_dy
            for margin in (0.025, 0.015, 0.008, 0.002):
                cand_x = ncx + cube_half_x + margin - hook_dx_inner
                ok_lift = False
                chosen_lz = lift_z
                for lz in (lift_z, tz + 0.08, tz + 0.065, tz + 0.055):
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        chosen_lz = lz
                        ok_lift = True
                        break
                if ok_lift:
                    if robot.move([cand_x, cand_y, down_z], 0.0):
                        hook_x = cand_x
                        hook_y = cand_y
                        hook_dy = cand_dy
                        lift_z = chosen_lz
                        rehooked = True
                        break
                    robot.move([cand_x, cand_y, chosen_lz], 0.0)
            if rehooked:
                break
        if not rehooked:
            break