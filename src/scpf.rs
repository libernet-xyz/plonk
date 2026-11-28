use crate::starkom::proto::plonk::v12 as proto;
use crate::utils;
use starkom_ff::PrimeField256;
use starkom_scpf::Encoder;

#[cfg(test)]
use {anyhow::Result, starkom_pcs::starkom::proto::pcs::v12 as pcs_proto, starkom_scpf::Decoder};

fn load_scalar<F: PrimeField256>(bytes: &[u8]) -> F {
    utils::load_scalar(bytes).unwrap()
}

fn push_scalars<F: PrimeField256>(encoder: &mut Encoder, values: &[Vec<u8>]) {
    encoder.push_scalars(values.iter().map(|value| load_scalar::<F>(value)));
}

fn push_hashes(encoder: &mut Encoder, hashes: &[Vec<u8>]) {
    encoder.push_hashes(hashes.iter().map(|hash| utils::load_hash(hash).unwrap()));
}

/// Transcodes the protobuf of a [PLONK proof](`proto::Proof`) to SCPF, with the layout specified in
/// `SCPF.md`.
///
/// REQUIRES: `proof` must come from [`Proof::to_proto`](`crate::Proof::to_proto`).
pub(crate) fn encode_proof<F: PrimeField256>(proof: &proto::Proof) -> Vec<u8> {
    let commitment = proof.commitment.as_ref().unwrap();
    let inner_proof = proof.inner_proof.as_ref().unwrap();

    let mut encoder = Encoder::default();
    encoder.push_scalars(
        proof
            .public_inputs
            .iter()
            .map(|input| load_scalar::<F>(&input.value)),
    );
    encoder.push_hashes(
        commitment
            .batches
            .iter()
            .skip(1) // skip the circuit batch
            .map(|batch| utils::load_hash(&batch.root).unwrap()),
    );
    encoder.push_u64(inner_proof.degree_bound);
    encoder.push_u64(inner_proof.security_bits.into());
    encoder.push_u64(inner_proof.blowup_log2.into());
    encoder.push_u64(inner_proof.fold_rate.into());
    encoder.push_u64(inner_proof.max_rounds.into());
    encoder.push_u64(inner_proof.grinding_bits.into());
    encoder.push_u64(inner_proof.nonce);
    for point in &inner_proof.points {
        push_scalars::<F>(&mut encoder, &point.v);
    }
    push_hashes(&mut encoder, &inner_proof.fri_roots);
    encoder.push_usize(inner_proof.folded_quotient.len());
    push_scalars::<F>(&mut encoder, &inner_proof.folded_quotient);
    for (opening, query) in inner_proof.openings.iter().zip(&inner_proof.queries) {
        for leaf_proof in &opening.proofs {
            push_scalars::<F>(&mut encoder, &leaf_proof.leaf_values);
            push_hashes(&mut encoder, &leaf_proof.merkle_path);
        }
        for fold in &query.folds {
            push_scalars::<F>(&mut encoder, &fold.coset_values);
            push_hashes(&mut encoder, &fold.merkle_path);
        }
    }
    encoder.finish::<proto::Proof>()
}

/// Reads `count` field elements from `decoder`, returning them in their protobuf encoding.
#[cfg(test)]
fn read_scalars<F: PrimeField256>(decoder: &mut Decoder, count: usize) -> Result<Vec<Vec<u8>>> {
    Ok(decoder
        .read_scalars::<F>(count)?
        .into_iter()
        .map(utils::store_scalar)
        .collect())
}

/// Reads `count` hashes from `decoder`, returning them in their protobuf encoding.
#[cfg(test)]
fn read_hashes(decoder: &mut Decoder, count: usize) -> Result<Vec<Vec<u8>>> {
    Ok(decoder
        .read_hashes(count)?
        .into_iter()
        .map(utils::store_hash)
        .collect())
}

/// Decodes the SCPF data of a PLONK proof back into its protobuf, with the layout specified in
/// `SCPF.md`. Returns an error if the data is invalid.
///
/// The layout omits what verifiers derive from the circuit and from the parameters of the proof:
/// the cells of the public inputs, the hash backends, the shapes of the batches and the root of the
/// circuit batch, the X-coordinates of the opened points, the query indices, and the number of
/// every repeated item but the coefficients of the folded quotient. They're taken from `shape`, a
/// protobuf of a proof with the same shape.
#[cfg(test)]
pub(crate) fn decode_proof<F: PrimeField256>(
    data: &[u8],
    shape: &proto::Proof,
) -> Result<proto::Proof> {
    let commitment = shape.commitment.as_ref().unwrap();
    let inner_proof = shape.inner_proof.as_ref().unwrap();
    let mut decoder = Decoder::new::<proto::Proof>(data)?;

    let values = read_scalars::<F>(&mut decoder, shape.public_inputs.len())?;
    let public_inputs = shape
        .public_inputs
        .iter()
        .zip(values)
        .map(|(input, value)| proto::proof::PublicInput {
            row: input.row,
            column: input.column,
            value,
        })
        .collect();
    let roots = read_hashes(&mut decoder, commitment.batches.len() - 1)?;
    let batches = commitment
        .batches
        .iter()
        .zip(std::iter::once(commitment.batches[0].root.clone()).chain(roots))
        .map(|(batch, root)| pcs_proto::commitment::Batch {
            base_field: batch.base_field,
            num_polys: batch.num_polys,
            root,
        })
        .collect();
    let degree_bound = decoder.read_u64()?;
    let security_bits = decoder.read_u64()?.try_into()?;
    let blowup_log2 = decoder.read_u64()?.try_into()?;
    let fold_rate = decoder.read_u64()?.try_into()?;
    let max_rounds = decoder.read_u64()?.try_into()?;
    let grinding_bits = decoder.read_u64()?.try_into()?;
    let nonce = decoder.read_u64()?;
    let points = inner_proof
        .points
        .iter()
        .map(|point| {
            Ok(pcs_proto::proof::Point {
                z: point.z.clone(),
                v: read_scalars::<F>(&mut decoder, point.v.len())?,
            })
        })
        .collect::<Result<_>>()?;
    let fri_roots = read_hashes(&mut decoder, inner_proof.fri_roots.len())?;
    let num_coefficients = decoder.read_usize()?;
    let folded_quotient = read_scalars::<F>(&mut decoder, num_coefficients)?;
    let mut openings = vec![];
    let mut queries = vec![];
    for (opening, query) in inner_proof.openings.iter().zip(&inner_proof.queries) {
        let proofs = opening
            .proofs
            .iter()
            .map(|leaf_proof| {
                Ok(pcs_proto::MerkleProof {
                    leaf_values: read_scalars::<F>(&mut decoder, leaf_proof.leaf_values.len())?,
                    merkle_path: read_hashes(&mut decoder, leaf_proof.merkle_path.len())?,
                })
            })
            .collect::<Result<_>>()?;
        openings.push(pcs_proto::proof::Opening { proofs });
        let folds = query
            .folds
            .iter()
            .map(|fold| {
                Ok(pcs_proto::query::LeafProof {
                    coset_values: read_scalars::<F>(&mut decoder, fold.coset_values.len())?,
                    merkle_path: read_hashes(&mut decoder, fold.merkle_path.len())?,
                })
            })
            .collect::<Result<_>>()?;
        queries.push(pcs_proto::Query {
            index: query.index,
            folds,
        });
    }
    decoder.finish()?;

    Ok(proto::Proof {
        public_inputs,
        commitment: Some(pcs_proto::Commitment {
            hash_backend: commitment.hash_backend.clone(),
            batches,
        }),
        inner_proof: Some(pcs_proto::Proof {
            hash_backend: inner_proof.hash_backend.clone(),
            degree_bound,
            security_bits,
            blowup_log2,
            fold_rate,
            max_rounds,
            grinding_bits,
            nonce,
            points,
            fri_roots,
            folded_quotient,
            openings,
            queries,
        }),
    })
}
