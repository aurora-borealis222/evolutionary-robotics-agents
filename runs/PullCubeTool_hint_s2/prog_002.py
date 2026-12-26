def perceive(robot, ctx):
    pts = np.asarray(robot.color_points('red'), dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        ctx['tool_xyz'] = None
        ctx['tool_yaw'] = 0.0
        cube_res = robot.find_color('blue')
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float) if cube_res is not None else None
        ctx['cube_yaw'] = float(cube_res[1]) if cube_res is not None else 0.0
        return

    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        ctx['tool_xyz'] = None
        ctx['tool_yaw'] = 0.0
        cube_res = robot.find_color('blue')
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float) if cube_res is not None else None
        ctx['cube_yaw'] = float(cube_res[1]) if cube_res is not None else 0.0
        return

    zs = pts[:, 2]
    z_lo_search = float(np.percentile(zs, 50))
    z_hi_search = float(np.percentile(zs, 99.5))
    if z_hi_search - z_lo_search < 0.004:
        z_top = float(np.median(zs))
        z_mad = float(np.median(np.abs(zs - z_top)))
    else:
        n_bins = min(200, max(5, int(math.ceil((z_hi_search - z_lo_search) / 0.002))))
        counts, edges = np.histogram(zs, bins=n_bins, range=(z_lo_search, z_hi_search))
        max_c = int(np.max(counts))
        thresh = max(2, int(0.25 * max_c)) if len(zs) < 150 else max(5, int(0.30 * max_c))
        peak_idx = int(np.argmax(counts))
        for idx in range(len(counts) - 1, -1, -1):
            if counts[idx] >= thresh:
                peak_idx = idx
                break
        z_peak = 0.5 * (float(edges[peak_idx]) + float(edges[peak_idx + 1]))
        band = zs[(zs >= z_peak - 0.006) & (zs <= z_peak + 0.006)]
        z_top = float(np.median(band)) if len(band) >= 5 else z_peak
        z_mad = float(np.median(np.abs(band - z_top))) if len(band) >= 5 else 0.002

    tool_z = z_top - 0.025

    z_dn = min(0.012, max(0.006, 4.0 * z_mad))
    top = pts[(zs >= z_top - z_dn) & (zs <= z_top + 0.012)]
    if len(top) < 15:
        top = pts[(zs >= z_top - 0.012) & (zs <= z_top + 0.012)]
    if len(top) < 15:
        top = pts[zs >= z_top - 0.020]
    if len(top) < 15:
        top = pts

    xy = top[:, :2]
    med_xy = np.median(xy, axis=0)
    dists = np.hypot(xy[:, 0] - med_xy[0], xy[:, 1] - med_xy[1])
    kept = xy[dists < 0.28]
    if len(kept) >= 15:
        xy = kept

    if len(xy) >= 40:
        dres = 0.01
        dx0 = float(np.min(xy[:, 0]))
        dy0 = float(np.min(xy[:, 1]))
        dix = np.floor((xy[:, 0] - dx0) / dres).astype(int)
        diy = np.floor((xy[:, 1] - dy0) / dres).astype(int)
        dnx = int(np.max(dix)) + 1
        dny = int(np.max(diy)) + 1
        if dnx <= 80 and dny <= 80:
            dgrid = np.zeros((dnx, dny), dtype=int)
            np.add.at(dgrid, (dix, diy), 1)
            padded = np.pad(dgrid, 1, mode='constant')
            nbr = (
                padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
                + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
                + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
            )
            ok = nbr[dix, diy] >= 2
            if int(np.sum(ok)) >= max(15, int(0.5 * len(xy))):
                xy = xy[ok]

    x_min = float(np.percentile(xy[:, 0], 1.0))
    x_max = float(np.percentile(xy[:, 0], 99.0))
    tx0 = 0.5 * (x_min + (x_max - 0.20))

    ty_cands = []
    handle_pts = xy[xy[:, 0] < tx0 + 0.140]
    if len(handle_pts) >= 10:
        hy_min = float(np.percentile(handle_pts[:, 1], 1.5))
        hy_max = float(np.percentile(handle_pts[:, 1], 98.5))
        ty_cands.append(0.5 * (hy_min + hy_max))
    hook_pts = xy[xy[:, 0] > tx0 + 0.155]
    if len(hook_pts) >= 10:
        ty_cands.append(float(np.percentile(hook_pts[:, 1], 99.0)) - 0.10)
    ty_cands.append(float(np.percentile(xy[:, 1], 1.0)) + 0.025)
    ty0 = float(np.median(ty_cands))

    tool_x = tx0
    tool_y = ty0
    matched = False

    res = 0.005
    nx1 = 30
    nx_tot = 40
    ny_handle = 10
    ny_tot = 25
    area_l = nx1 * ny_handle + (nx_tot - nx1) * ny_tot

    pad = 0.06
    gx0 = float(np.min(xy[:, 0])) - pad
    gy0 = float(np.min(xy[:, 1])) - pad
    gnx = int(math.ceil((float(np.max(xy[:, 0])) + pad - gx0) / res)) + 1
    gny = int(math.ceil((float(np.max(xy[:, 1])) + pad - gy0) / res)) + 1

    if gnx >= nx_tot and gny >= ny_tot and gnx <= 200 and gny <= 200:
        ix = np.clip(np.floor((xy[:, 0] - gx0) / res).astype(int), 0, gnx - 1)
        iy = np.clip(np.floor((xy[:, 1] - gy0) / res).astype(int), 0, gny - 1)
        occ = np.zeros((gnx, gny), dtype=int)
        occ[ix, iy] = 1

        if gnx >= 3 and gny >= 3:
            inner_nbr = (
                occ[:-2, 1:-1] + occ[2:, 1:-1] + occ[1:-1, :-2] + occ[1:-1, 2:]
            )
            fill_mask = (occ[1:-1, 1:-1] == 0) & (inner_nbr >= 3)
            occ[1:-1, 1:-1][fill_mask] = 1

        n_occ = int(np.sum(occ))
        ps = np.zeros((gnx + 1, gny + 1), dtype=int)
        ps[1:, 1:] = np.cumsum(np.cumsum(occ, axis=0), axis=1)

        sx = gnx - nx_tot + 1
        sy = gny - ny_tot + 1
        s1 = (
            ps[nx1:nx1 + sx, ny_handle:ny_handle + sy]
            - ps[0:sx, ny_handle:ny_handle + sy]
            - ps[nx1:nx1 + sx, 0:sy]
            + ps[0:sx, 0:sy]
        )
        s2 = (
            ps[nx_tot:nx_tot + sx, ny_tot:ny_tot + sy]
            - ps[nx1:nx1 + sx, ny_tot:ny_tot + sy]
            - ps[nx_tot:nx_tot + sx, 0:sy]
            + ps[nx1:nx1 + sx, 0:sy]
        )
        inter = s1 + s2
        union = n_occ + area_l - inter
        iou = np.where(union > 0, inter / union.astype(float), 0.0)

        best_inter = int(np.max(inter))
        best_iou = float(np.max(iou))
        best_prec = best_inter / float(max(1, n_occ))
        if best_inter >= max(10, int(0.45 * n_occ)) and (best_iou > 0.25 or best_prec >= 0.55):
            mask = iou >= (best_iou - 0.004)
            bi, bj = np.nonzero(mask)
            if len(bi) > 0:
                tool_x = float(gx0 + np.mean(bi) * res)
                tool_y = float(gy0 + np.mean(bj) * res + 0.025)
                matched = True

    u_all = xy[:, 0] - tool_x
    v_all = xy[:, 1] - tool_y
    pad_e = 0.012
    in_handle = (u_all >= -pad_e) & (u_all <= 0.20 + pad_e) & (v_all >= -0.025 - pad_e) & (v_all <= 0.025 + pad_e)
    in_hook = (u_all >= 0.15 - pad_e) & (u_all <= 0.20 + pad_e) & (v_all >= -pad_e) & (v_all <= 0.10 + pad_e)
    inl = xy[in_handle | in_hook]
    if len(inl) >= 25:
        u = inl[:, 0] - tool_x
        v = inl[:, 1] - tool_y

        tx_cands = []
        x_l = float(np.percentile(inl[:, 0], 0.5))
        x_r = float(np.percentile(inl[:, 0], 99.5))
        if 0.185 <= (x_r - x_l) <= 0.215:
            tx_cands.append(0.5 * (x_l + (x_r - 0.20)))
        hook_in = inl[v > 0.035]
        if len(hook_in) >= 15:
            kx_l = float(np.percentile(hook_in[:, 0], 1.0))
            kx_r = float(np.percentile(hook_in[:, 0], 99.0))
            if 0.038 <= (kx_r - kx_l) <= 0.062:
                tx_cands.append(0.5 * (kx_l + kx_r) - 0.175)

        ty_ref_cands = []
        h_in = inl[u < 0.140]
        if len(h_in) >= 20:
            hy_b = float(np.percentile(h_in[:, 1], 0.5))
            hy_t = float(np.percentile(h_in[:, 1], 99.5))
            if 0.038 <= (hy_t - hy_b) <= 0.062:
                ty_ref_cands.append(0.5 * (hy_b + hy_t))
        k_in = inl[u > 0.158]
        if len(k_in) >= 20:
            ky_b = float(np.percentile(k_in[:, 1], 0.5))
            ky_t = float(np.percentile(k_in[:, 1], 99.5))
            if 0.110 <= (ky_t - ky_b) <= 0.140:
                ty_ref_cands.append(0.5 * (ky_b + ky_t) - 0.0375)

        if len(tx_cands) > 0:
            tx_ref = float(np.mean(tx_cands))
            if (not matched) or abs(tx_ref - tool_x) <= 0.008:
                tool_x = tx_ref
        if len(ty_ref_cands) > 0:
            ty_ref = float(np.mean(ty_ref_cands))
            if (not matched) or abs(ty_ref - tool_y) <= 0.008:
                tool_y = ty_ref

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
    for dx in (0.025, 0.03, 0.04, 0.05, 0.06, 0.07):
        cand_x = tx + dx
        chosen_lz = None
        for lz in (tz + 0.10, tz + 0.08, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lz = lz
                break
        if chosen_lz is not None:
            for gz in (tz, tz + 0.006, tz + 0.012):
                if robot.move([cand_x, grasp_y, gz], 0.0):
                    grasp_dx = dx
                    grasp_z = gz
                    lift_z = chosen_lz
                    grasped = True
                    break
            if grasped:
                break
            robot.move([cand_x, grasp_y, chosen_lz], 0.0)

    robot.close()
    if not robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0):
        for lz in (tz + 0.08, tz + 0.065):
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                lift_z = lz
                break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])
    start_x = float(ctx.get('grasp_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    start_y = float(ctx.get('grasp_y', ctx['tool_xyz'][1]))

    dy_cands = [0.0625, 0.070, 0.055, 0.075, 0.050]
    dy_cands.sort(key=lambda d: abs(cy - d))

    hook_x = None
    hook_y = cy - dy_cands[0]
    chosen_dy = dy_cands[0]
    chosen_lift_z = lift_z
    chosen_down_z = tz + 0.008

    for hdy in dy_cands:
        cand_y = cy - hdy
        for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
            cand_x = cx + 0.02 + margin - hook_dx_inner
            ok_lift = False
            for lz in (lift_z, tz + 0.08, tz + 0.065):
                if robot.move([cand_x, cand_y, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
                mid_x = 0.5 * (start_x + cand_x)
                mid_y = 0.5 * (start_y + cand_y)
                if robot.move([mid_x, mid_y, lz], 0.0):
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        chosen_lift_z = lz
                        ok_lift = True
                        break
            if ok_lift:
                ok_down = False
                for dz in (tz + 0.008, tz + 0.014, tz + 0.020):
                    if robot.move([cand_x, cand_y, dz], 0.0):
                        chosen_down_z = dz
                        ok_down = True
                        break
                if ok_down:
                    hook_x = cand_x
                    hook_y = cand_y
                    chosen_dy = hdy
                    break
                robot.move([cand_x, cand_y, chosen_lift_z], 0.0)
        if hook_x is not None:
            break

    if hook_x is None:
        hook_y = cy - dy_cands[0]
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, chosen_down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    hook_dy = ctx['hook_dy']
    tz = float(ctx['tool_xyz'][2])

    for attempt in range(2):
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
        curr_z = down_z
        for i in range(1, steps + 1):
            nx = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx, hook_y, curr_z], 0.0):
                curr_x = nx
            else:
                moved = False
                for dz in (curr_z + 0.006, tz + 0.016):
                    if robot.move([nx, hook_y, dz], 0.0):
                        curr_x = nx
                        curr_z = dz
                        moved = True
                        break
                if not moved:
                    break

        robot.move([curr_x, hook_y, lift_z], 0.0)
        if not robot.move([curr_x, hook_y - 0.10, lift_z], 0.0):
            if not robot.move([curr_x, hook_y + 0.10, lift_z], 0.0):
                robot.move([curr_x - 0.08, hook_y, lift_z], 0.0)

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 1:
            break

        dy_cands = [hook_dy, 0.0625, 0.070, 0.055]
        rehooked = False
        for hdy in dy_cands:
            cand_y = ncy - hdy
            for margin in (0.025, 0.015, 0.008):
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                if robot.move([cand_x, cand_y, lift_z], 0.0) and robot.move([cand_x, cand_y, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = cand_y
                    hook_dy = hdy
                    rehooked = True
                    break
            if rehooked:
                break
        if not rehooked:
            break