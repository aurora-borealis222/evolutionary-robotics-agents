def perceive(robot, ctx):
    raw = robot.color_points('red')
    pts = np.asarray(raw, dtype=float)
    if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
        pts = pts[:, :3]
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
    else:
        pts = np.zeros((0, 3), dtype=float)

    if len(pts) == 0:
        tool_res = robot.find_color('red')
        if tool_res is not None:
            txyz, tyaw = tool_res
            ctx['tool_xyz'] = np.array(txyz, dtype=float)
            ctx['tool_yaw'] = 0.0
        else:
            ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
            ctx['tool_yaw'] = 0.0
    else:
        # Remove distant outliers around the dominant median cluster.
        med = np.median(pts, axis=0)
        dxy = np.hypot(pts[:, 0] - med[0], pts[:, 1] - med[1])
        keep = (dxy < 0.28) & (np.abs(pts[:, 2] - med[2]) < 0.10)
        if np.sum(keep) >= 10:
            pts = pts[keep]

        # Robustly detect the top surface plane height z_top via smoothed histogram.
        z = pts[:, 2]
        z_lo = float(np.percentile(z, 1.0))
        z_hi = float(np.percentile(z, 99.5))
        if z_hi - z_lo < 0.006:
            z_top = float(np.median(z))
        else:
            bins = np.arange(z_lo - 0.001, z_hi + 0.004, 0.002)
            if len(bins) < 4:
                z_top = float(np.percentile(z, 90.0))
            else:
                hist, edges = np.histogram(z, bins=bins)
                centers = 0.5 * (edges[:-1] + edges[1:])
                padded = np.pad(hist.astype(float), (1, 1), mode='constant')
                smooth = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
                max_s = float(np.max(smooth))
                # Pick the highest significant peak (top face of the 0.05 m tall tool).
                cand_idx = np.where(smooth >= max(3.0, 0.20 * max_s))[0]
                if len(cand_idx) > 0:
                    peak_z = float(centers[cand_idx[-1]])
                else:
                    peak_z = float(centers[int(np.argmax(smooth))])
                band = z[(z >= peak_z - 0.005) & (z <= peak_z + 0.005)]
                if len(band) >= 5:
                    z_top = float(np.median(band))
                else:
                    z_top = peak_z

        tool_z = z_top - 0.025

        # Keep all tool surface points (top and vertical side faces) in the tool's z-range.
        z_mask = (pts[:, 2] >= z_top - 0.055) & (pts[:, 2] <= z_top + 0.008)
        tool_pts = pts[z_mask] if np.sum(z_mask) >= 15 else pts

        # Drop isolated outlier points in XY using a coarse 1.5 cm occupancy filter.
        if len(tool_pts) >= 40:
            x0 = float(np.min(tool_pts[:, 0]))
            y0 = float(np.min(tool_pts[:, 1]))
            ix = np.floor((tool_pts[:, 0] - x0) / 0.015).astype(int)
            iy = np.floor((tool_pts[:, 1] - y0) / 0.015).astype(int)
            stride = int(np.max(iy)) + 3
            keys = ix * stride + iy
            uniq, counts = np.unique(keys, return_counts=True)
            key_to_cnt = dict(zip(uniq.tolist(), counts.tolist()))
            nbr_ok = np.zeros(len(tool_pts), dtype=bool)
            for i in range(len(tool_pts)):
                k = int(keys[i])
                c = 0
                for dx_c in (-1, 0, 1):
                    for dy_c in (-1, 0, 1):
                        c += key_to_cnt.get(k + dx_c * stride + dy_c, 0)
                if c >= 3:
                    nbr_ok[i] = True
            if np.sum(nbr_ok) >= 20:
                tool_pts = tool_pts[nbr_ok]

        xy = tool_pts[:, :2]
        x_min = float(np.percentile(xy[:, 0], 1.0))
        x_max = float(np.percentile(xy[:, 0], 99.0))
        y_min = float(np.percentile(xy[:, 1], 1.0))
        y_max = float(np.percentile(xy[:, 1], 99.0))
        tx0 = 0.5 * (x_min + (x_max - 0.20))
        ty0 = 0.5 * ((y_min + 0.025) + (y_max - 0.10))

        # Uniformly resample in 2D XY (5 mm cells) so dense side faces do not
        # outweigh sparser opposite edges during CAD footprint fitting.
        if len(xy) > 80:
            gx0 = float(np.min(xy[:, 0]))
            gy0 = float(np.min(xy[:, 1]))
            gix = np.floor((xy[:, 0] - gx0) / 0.005).astype(int)
            giy = np.floor((xy[:, 1] - gy0) / 0.005).astype(int)
            gstride = int(np.max(giy)) + 2
            gkeys = gix * gstride + giy
            uniq_k, inv_idx = np.unique(gkeys, return_inverse=True)
            sums_x = np.bincount(inv_idx, weights=xy[:, 0])
            sums_y = np.bincount(inv_idx, weights=xy[:, 1])
            cnts = np.bincount(inv_idx).astype(float)
            fxy = np.column_stack((sums_x / cnts, sums_y / cnts))
        else:
            fxy = xy

        if len(fxy) > 800:
            idx = np.linspace(0, len(fxy) - 1, 800, dtype=int)
            px = fxy[idx, 0]
            py = fxy[idx, 1]
        else:
            px = fxy[:, 0]
            py = fxy[:, 1]

        # Exact 2D CAD footprint containment fit (union of handle and hook boxes):
        # Handle: x in [0.00, 0.20], y in [-0.025, 0.025]
        # Hook:   x in [0.15, 0.20], y in [0.000, 0.100]
        def fit_xy(tx_vals, ty_vals, cap, tol_margin):
            tgx, tgy = np.meshgrid(tx_vals, ty_vals, indexing='ij')
            tgx = tgx.ravel()
            tgy = tgy.ravel()
            losses = np.empty(len(tgx), dtype=float)
            for s in range(0, len(tgx), 128):
                tx_b = tgx[s:s + 128, None]
                ty_b = tgy[s:s + 128, None]
                dx = px[None, :] - tx_b
                dy = py[None, :] - ty_b
                ex1 = np.maximum(np.maximum(-dx, dx - 0.20), 0.0)
                ey1 = np.maximum(np.maximum(-0.025 - dy, dy - 0.025), 0.0)
                out1 = ex1 * ex1 + ey1 * ey1
                ex2 = np.maximum(np.maximum(0.15 - dx, dx - 0.20), 0.0)
                ey2 = np.maximum(np.maximum(-dy, dy - 0.10), 0.0)
                out2 = ex2 * ex2 + ey2 * ey2
                d_out = np.sqrt(np.minimum(out1, out2))
                losses[s:s + 128] = np.mean(np.minimum(d_out, cap), axis=1)
            min_loss = float(np.min(losses))
            mask = losses <= (min_loss + tol_margin)
            return float(np.mean(tgx[mask])), float(np.mean(tgy[mask]))

        tx1, ty1 = fit_xy(
            np.linspace(tx0 - 0.04, tx0 + 0.04, 21),
            np.linspace(ty0 - 0.04, ty0 + 0.04, 21),
            cap=0.030,
            tol_margin=0.00015,
        )
        tx2, ty2 = fit_xy(
            np.linspace(tx1 - 0.008, tx1 + 0.008, 17),
            np.linspace(ty1 - 0.008, ty1 + 0.008, 17),
            cap=0.015,
            tol_margin=0.00005,
        )
        tool_x, tool_y = fit_xy(
            np.linspace(tx2 - 0.002, tx2 + 0.002, 17),
            np.linspace(ty2 - 0.002, ty2 + 0.002, 17),
            cap=0.010,
            tol_margin=0.00002,
        )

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

    robot.open()
    found = False
    for dx in (0.03, 0.04, 0.05, 0.06, 0.07, 0.08):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.085, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (tz, tz + 0.005):
                    if robot.move([cand_x, grasp_y, gz], 0.0):
                        grasp_dx = dx
                        grasp_z = gz
                        lift_z = lz
                        found = True
                        break
                if found:
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if found:
            break

    robot.close()
    if not robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0):
        for lz in (tz + 0.085, tz + 0.075, tz + 0.065):
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                lift_z = lz
                break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_z'] = grasp_z
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.062
    ctx['down_z'] = tz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is None:
        cube_res = robot.find_color('blue')
        if cube_res is not None:
            cube_xyz = np.array(cube_res[0], dtype=float)
            ctx['cube_xyz'] = cube_xyz
            ctx['cube_yaw'] = float(cube_res[1])
        else:
            return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])

    hook_x = None
    hook_y = cy - ctx['hook_dy']
    chosen_dy = ctx['hook_dy']
    chosen_lift_z = lift_z

    # First try lifting over the cube and dropping behind it.
    for hdy in (0.062, 0.056, 0.068, 0.050):
        cand_y = cy - hdy
        for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
            cand_x = cx + 0.02 + margin - hook_dx_inner
            ok_lift = False
            for lz in (lift_z, tz + 0.085, tz + 0.070):
                if robot.move([cand_x, cand_y, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
            if ok_lift:
                if robot.move([cand_x, cand_y, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = cand_y
                    chosen_dy = hdy
                    break
                robot.move([cand_x, cand_y, chosen_lift_z], 0.0)
        if hook_x is not None:
            break

    # Fallback: approach from the -y side clear of the cube at down_z, then slide in +y.
    if hook_x is None:
        clear_y = cy - 0.14
        for hdy in (0.062, 0.056, 0.050, 0.045):
            cand_y = cy - hdy
            for margin in (0.025, 0.016, 0.008):
                cand_x = cx + 0.02 + margin - hook_dx_inner
                if robot.move([cand_x, clear_y, down_z], 0.0):
                    if robot.move([cand_x, cand_y, down_z], 0.0):
                        hook_x = cand_x
                        hook_y = cand_y
                        chosen_dy = hdy
                        break
            if hook_x is not None:
                break

    if hook_x is None:
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        hook_y = cy - chosen_dy
        robot.move([hook_x, hook_y, down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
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
        steps = max(1, int(math.ceil(dist_x / 0.05)))
        curr_x = hook_x
        for i in range(1, steps + 1):
            nx = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx, hook_y, down_z], 0.0):
                curr_x = nx

        # Lift and clear the cube before re-observing.
        lifted = False
        for lz in (lift_z, tz + 0.085, tz + 0.070):
            if robot.move([curr_x, hook_y, lz], 0.0):
                lift_z = lz
                lifted = True
                break
        if lifted:
            robot.move([curr_x, hook_y - 0.10, lift_z], 0.0)
        else:
            robot.move([curr_x, hook_y - 0.10, down_z], 0.0)

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        rehooked = False
        for hdy in (hook_dy, 0.062, 0.056, 0.050):
            cand_y = ncy - hdy
            for margin in (0.025, 0.015, 0.008):
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                for lz in (lift_z, tz + 0.085, tz + 0.070):
                    if robot.move([cand_x, cand_y, lz], 0.0) and robot.move([cand_x, cand_y, down_z], 0.0):
                        hook_x = cand_x
                        hook_y = cand_y
                        hook_dy = hdy
                        lift_z = lz
                        rehooked = True
                        break
                if rehooked:
                    break
            if rehooked:
                break
        if not rehooked:
            clear_y = ncy - 0.14
            for hdy in (hook_dy, 0.062, 0.056, 0.050):
                cand_y = ncy - hdy
                for margin in (0.025, 0.015, 0.008):
                    cand_x = ncx + 0.02 + margin - hook_dx_inner
                    if robot.move([cand_x, clear_y, down_z], 0.0) and robot.move([cand_x, cand_y, down_z], 0.0):
                        hook_x = cand_x
                        hook_y = cand_y
                        hook_dy = hdy
                        rehooked = True
                        break
                if rehooked:
                    break
        if not rehooked:
            break